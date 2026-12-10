# 08_build_contexts.py — 오라클 문맥 (2026-10-13, 결정 ㊲·㊶)
# 규칙(결과 보기 전 고정):
#   1. 정답 조항(반사실은 CF_ 조항)을 항상 넣고, 나머지 k−1개(정답 없음은 k개)를 검색으로 채운다.
#   2. 검색 질의 = 질문 문장 그대로. Dense(BGE-M3)·BM25(Kiwi) 순위를 RRF(k=60)로 결합.
#   3. 후보: 문항과 같은 주제의 조항만. 정답 조항·반사실 원본 조항·삭제 조항 제외.
#   4. 같은 문서(정답 조항의 문서, 정답 없음은 문항 기관·주제의 문서) 조항 상한: k=3→0, k=5→1, k=10→3 (결정 ㊶ (나)).
#      RRF 순위 위에서부터 상한을 넘지 않게 고른다 → k=3 ⊂ k=5 ⊂ k=10 (작은 k의 방해 문서는 큰 k에 모두 들어감).
#   5. 반사실: 원래 값을 담은 조항을 후보에서 뺀다(결정 ㊲ (가)).
#      자동 규칙 = 원래 값(숫자+단위, 예 "15일", "15 일")이 본문에 있으면 제외.
#      단위가 표 머리글에만 있는 표("| 결혼 | 본인 | 5 |")는 자동 규칙이 못 잡으므로 문항별 정규식으로 추가 제외
#      (문항의 exclude_distractor_patterns 또는 --cf-rules 파일). 남은 방해 문서 중 원래 숫자가 맨숫자로 든 것은 요약에 검토 목록으로 남긴다.
#   6. 순서: 문맥마다 시드(전체 시드|item_id|k의 sha256)로 k개를 무작위 배열, gold_position(1부터) 기록.
#   7. input_tokens: 모델마다 템플릿 후보 T1~T4를 실제 채팅 템플릿에 넣어 센 값 중 최댓값(템플릿 선택 전이므로 가장 긴 경우).
#      --ctx-limit(기본 8192)를 넘거나, --max-new-tokens를 주면 input+max_new가 넘는 문맥이 있으면 아무 파일도 쓰지 않고 멈춘다
#      (넘을 때의 처리 규칙은 아직 없음 → 보고서 {이름}_overlimit.json을 보고 규칙을 정한 뒤 다시 실행).
#   8. 한 번 만들면 고정. 이미 있으면 덮어쓰지 않는다. 모든 양자화·KV 조건이 같은 context_id를 받는다.
#
# 사용 (PC, 콘다 ragex, GPU — llama.cpp와 동시에 돌리지 않는다):
#   python scripts\08_build_contexts.py --items data\evalset\pilot30.jsonl --index data\index\pilot ^
#       --corpus data\corpus data\corpus_pilot --cf data\counterfactual\CF_clauses_pilot.jsonl ^
#       --cf-rules configs\cf_exclusion_pilot.json --k 10 --out data\contexts\pilot_k{k}.jsonl
#   python scripts\08_build_contexts.py --items data\evalset\items_ko.jsonl --index data\index\main ^
#       --corpus data\corpus --cf data\counterfactual\CF_clauses.jsonl --k 3 5 10 --out data\contexts\ko_k{k}.jsonl
import argparse, hashlib, json, os, pickle, re, sys, datetime
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import (load_jsonl, write_jsonl, load_clauses, render_docs, bm25_tokens, file_sha256, package_versions,
                        build_messages, count_input_tokens, TEMPLATE_IDS)

SEED = 20261012
TOKENIZERS = {'qwen3': 'Qwen3-4B', 'exaone': 'EXAONE-3.5-2.4B', 'gemma3': 'gemma-3-4b-it'}  # models\ 아래 원본 폴더

# ---------- 검색 ----------
class Retriever:
    def __init__(self, index_dir, device):
        self.meta = json.load(open(os.path.join(index_dir, 'index_meta.json'), encoding='utf-8'))
        self.ids = json.load(open(os.path.join(index_dir, 'clause_ids.json'), encoding='utf-8'))
        self.emb = np.load(os.path.join(index_dir, 'bge_m3_dense.npy'))
        with open(os.path.join(index_dir, 'bm25.pkl'), 'rb') as f:
            self.bm25 = pickle.load(f)
        self.rrf_k = self.meta['fusion']['k']
        self.device = device

    def encode_queries(self, qs):
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer
        d = self.meta['dense']
        path = snapshot_download(d['model'], revision=d['revision'], local_files_only=True,
                                 ignore_patterns=['onnx/*', '*.onnx', 'imgs/*', 'colbert_linear.pt', 'sparse_linear.pt', '*.md'])
        m = SentenceTransformer(path, device=self.device)
        m.max_seq_length = d['max_seq_length']
        if self.device.startswith('cuda'):
            m.half()
        return m.encode(qs, batch_size=16, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    @staticmethod
    def _ranks(scores):
        # 점수 내림차순, 동점은 clause_id 순(ids가 정렬돼 있으므로 stable 정렬). 순위는 1부터.
        order = np.argsort(-scores, kind='stable')
        r = np.empty(len(scores), dtype=np.int64)
        r[order] = np.arange(1, len(scores) + 1)
        return r

    def rank(self, q_emb, q_text):
        rd = self._ranks(self.emb @ q_emb)
        rb = self._ranks(np.asarray(self.bm25.get_scores(bm25_tokens(q_text)), dtype=np.float64))
        rrf = 1.0 / (self.rrf_k + rd) + 1.0 / (self.rrf_k + rb)
        order = np.argsort(-rrf, kind='stable')
        return [(self.ids[i], int(rd[i]), int(rb[i])) for i in order]   # RRF 순서

# ---------- 반사실 제외 규칙 ----------
def value_regex(v):
    m = re.fullmatch(r'\s*([\d,\.]+)\s*(.+?)\s*', v)
    assert m, f'원래 값 형식을 읽을 수 없다: {v}'
    num, unit = m.group(1).replace(',', ''), m.group(2)
    num_pat = r',?'.join(re.escape(ch) for ch in num)  # 25000 ↔ 25,000 모두
    unit_pat = r'\s*'.join(re.escape(ch) for ch in unit)  # "시간" ↔ "시 간"(균등 배분 띄어쓰기)
    # 맨숫자(검토용): 단위 없이 표 칸에 든 숫자("| 5 |", "5<br>1")만 찾는다
    return (re.compile(r'(?<![\d,.])' + num_pat + r'\s*' + unit_pat),
            re.compile(r'(?:^|[|>\s])' + num_pat + r'\s*(?=\||<br|$)', re.M))

def ctx_seed(seed, item_id, k):
    return int(hashlib.sha256(f'{seed}|{item_id}|k{k}'.encode()).hexdigest()[:8], 16)

# ---------- 메인 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True)
    ap.add_argument('--index', required=True)
    ap.add_argument('--corpus', nargs='+', required=True)
    ap.add_argument('--cf', nargs='*', default=[])
    ap.add_argument('--cf-rules', default=None, help='{item_id: [정규식, ...]} JSON (문항 필드 exclude_distractor_patterns에 더해짐)')
    ap.add_argument('--k', nargs='+', type=int, required=True)
    ap.add_argument('--same-doc-cap', default='3:0,5:1,10:3')
    ap.add_argument('--out', required=True, help='{k}가 들어간 경로, 예: data\\contexts\\ko_k{k}.jsonl')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--models-dir', default=r'C:\labex\models')
    ap.add_argument('--no-tokens', action='store_true', help='모델 토크나이저 토큰 수 계산과 상한 확인을 건너뜀(점검용 전용)')
    ap.add_argument('--ctx-limit', type=int, default=8192, help='문맥 길이 상한(llama.cpp -c)')
    ap.add_argument('--max-new-tokens', type=int, default=None, help='최대 생성 길이(결정 ⑤ 미정 → 정해지면 넣는다)')
    ap.add_argument('--allow-draft', action='store_true', help='검수 전(review=pending) 문항도 허용(점검용, 확정본 아님)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--length-rule', choices=['none', 'skip-extra'], default='none',
                    help='skip-extra(결정 59): 가장 큰 k 문맥이 상한을 넘으면, 더 작은 k에 없는 추가 방해 문서 중 가장 긴 것을 빼고 '
                         'RRF 다음 순위로 채우기를 상한 안에 들 때까지 반복(정답·작은 k 문서는 그대로 → k 포함 관계 유지)')
    a = ap.parse_args()

    assert '{k}' in a.out
    cap = {int(x.split(':')[0]): int(x.split(':')[1]) for x in a.same_doc_cap.split(',')}
    outs = {k: a.out.replace('{k}', str(k)) for k in a.k}
    meta_path = a.out.replace('_k{k}', '').replace('{k}', '').replace('.jsonl', '_meta.json')
    for p in list(outs.values()) + [meta_path]:
        if os.path.exists(p) and not a.overwrite:
            sys.exit(f'{p}가 이미 있다(문맥은 한 번 만들면 고정). 다시 만들려면 --overwrite')

    # 문항
    items = load_jsonl(a.items)
    pend = [it['item_id'] for it in items if it.get('review') == 'pending']
    if pend and not a.allow_draft:
        sys.exit(f'검수 전 문항 {len(pend)}개(예: {pend[:3]}). 확정본을 넣거나 점검용이면 --allow-draft')
    items = [it for it in items if it.get('review') not in ('삭제', 'delete', 'deleted')]
    assert len({it['item_id'] for it in items}) == len(items), '중복 item_id'

    # 조항·문서
    R = Retriever(a.index, a.device)
    for d in a.corpus:
        want = R.meta['corpus'].get(os.path.normpath(d))
        got = file_sha256(os.path.join(d, 'clauses.jsonl'))
        assert want == got, f'{d}\\clauses.jsonl이 인덱스를 만든 때와 다르다 → 05를 다시 실행'
    C = load_clauses(a.corpus, a.cf)
    assert set(R.ids) == {i for i in C if not i.startswith('CF_')}, '--corpus 조항 집합이 인덱스와 다르다'
    docs = [r for d in a.corpus for r in load_jsonl(os.path.join(d, 'documents.jsonl'))]
    cf_rules = json.load(open(a.cf_rules, encoding='utf-8')) if a.cf_rules else {}

    # 질의 순위
    q_emb = R.encode_queries([it['question'] for it in items])
    ranked = {it['item_id']: R.rank(q_emb[j], it['question']) for j, it in enumerate(items)}

    # 토크나이저
    toks = {}
    if not a.no_tokens:
        from transformers import AutoTokenizer
        for key, folder in TOKENIZERS.items():
            toks[key] = AutoTokenizer.from_pretrained(os.path.join(a.models_dir, folder), trust_remote_code=(key == 'exaone'))

    rows = {k: [] for k in a.k}
    review = []
    budget = a.ctx_limit - (a.max_new_tokens or 0)
    length_log = []
    def ctx_tokens(order, question):
        block = render_docs([C[i] for i in order])
        by_tpl = {m: {tid: count_input_tokens(t, m, build_messages(tid, m, block, question)) for tid in TEMPLATE_IDS}
                  for m, t in toks.items()}
        return block, by_tpl
    stat = {'excluded_by_cf': {}, 'same_doc': {k: Counter() for k in a.k}, 'gold_position': {k: Counter() for k in a.k}}
    for it in items:
        iid, typ = it['item_id'], it['type']
        gold = list(it.get('gold_clause_ids') or [])
        for g in gold:
            assert g in C, f'{iid}: 정답 조항 {g}가 없다(반사실이면 --cf 확인)'
        if gold:
            gold_docs = {C[g]['doc_id'] for g in gold}
        else:
            gold_docs = {d['doc_id'] for d in docs if d['기관'] == it['기관'] and d['주제'] == it['주제']}
        excl = set(gold) | ({it['original_clause_id']} if it.get('original_clause_id') else set())

        cf_pats, bare = [], None
        if typ == 'counterfactual':
            full, bare = value_regex(it['exclude_distractor_value'])
            cf_pats = [full] + [re.compile(p) for p in it.get('exclude_distractor_patterns', []) + cf_rules.get(iid, [])]

        cands, n_cf = [], 0
        for cid, rd, rb in ranked[iid]:
            c = C[cid]
            if cid in excl or c.get('deleted') or c['주제'] != it['주제']:
                continue
            if cf_pats and any(p.search(c['text']) for p in cf_pats):
                n_cf += 1
                continue
            cands.append((cid, rd, rb, c['doc_id'] in gold_docs))
        if typ == 'counterfactual':
            stat['excluded_by_cf'][iid] = n_cf
        rank_of = {cid: r for r, (cid, _, _) in enumerate(ranked[iid], 1)}

        prev_ids = set()
        for k in sorted(a.k):
            need = k - len(gold)
            banned, skipped = set(), []
            while True:
                pick, n_same = [], 0
                for cid, rd, rb, same in cands:
                    if len(pick) == need:
                        break
                    if cid in banned:
                        continue
                    if same:
                        if n_same >= cap[k]:
                            continue
                        n_same += 1
                    pick.append({'clause_id': cid, 'rrf_rank': rank_of[cid], 'dense_rank': rd, 'bm25_rank': rb, 'same_doc': same})
                assert len(pick) == need, f'{iid} k={k}: 방해 문서 후보 부족 ({len(pick)}/{need})'
                s = ctx_seed(a.seed, iid, k)
                ids = gold + [p['clause_id'] for p in pick]
                perm = np.random.default_rng(s).permutation(len(ids))
                order = [ids[i] for i in perm]
                by_tpl = None
                if toks:
                    block, by_tpl = ctx_tokens(order, it['question'])
                if (a.length_rule == 'skip-extra' and toks and k == max(a.k)
                        and max(max(v.values()) for v in by_tpl.values()) > budget):
                    extra = [p['clause_id'] for p in pick if p['clause_id'] not in prev_ids]
                    assert extra, f'{iid} k={k}: 뺄 수 있는 추가 방해 문서가 없는데 상한 초과'
                    drop = max(extra, key=lambda i: (len(C[i]['text']), i))
                    banned.add(drop); skipped.append({'clause_id': drop, 'chars': len(C[drop]['text']), 'rrf_rank': rank_of[drop]})
                    continue
                break
            prev_ids = {p['clause_id'] for p in pick}
            if skipped:
                length_log.append({'context_id': f'{iid}_k{k}', 'skipped': skipped})
            gpos = [order.index(g) + 1 for g in gold]
            row = {'context_id': f'{iid}_k{k}', 'item_id': iid, 'k': k, 'type': typ, '주제': it['주제'],
                   'doc_order': order, 'gold_position': gpos[0] if gpos else None, 'gold_positions': gpos,
                   'seed': s, 'n_same_doc': n_same, 'distractors': pick}
            if skipped:
                row['length_skipped'] = skipped
            if toks:
                row['docs_tokens'] = {m: len(t(block, add_special_tokens=False)['input_ids']) for m, t in toks.items()}
                row['input_tokens'] = {m: max(v.values()) for m, v in by_tpl.items()}
                row['input_tokens_by_template'] = by_tpl
            rows[k].append(row)
            stat['same_doc'][k][n_same] += 1
            stat['gold_position'][k][gpos[0] if gpos else 0] += 1

        if bare is not None:   # 반사실: 최대 k 문맥의 방해 문서 중 원래 숫자가 맨숫자로 든 것 → 사람 검토
            kmax = max(a.k)
            for p in rows[kmax][-1]['distractors']:
                t = C[p['clause_id']]['text']
                for m in bare.finditer(t):
                    review.append({'item_id': iid, 'clause_id': p['clause_id'], '기관': C[p['clause_id']]['기관'],
                                   'snippet': t[max(0, m.start()-40): m.end()+40].replace('\n', ' ')})
                    break

    # 8K 상한 확인 (결정 ⑤ 최대 생성 길이가 정해지면 --max-new-tokens로 함께 확인)
    tok_stat, over = {}, []
    if toks:
        for k in a.k:
            for r in rows[k]:
                for m, n in r['input_tokens'].items():
                    if n > budget:
                        over.append({'context_id': r['context_id'], 'model': m, 'input_tokens': n, 'budget': budget,
                                     'by_template': r['input_tokens_by_template'][m],
                                     'longest_docs': sorted(((C[i]['chars'] if 'chars' in C[i] else len(C[i]['text']), i) for i in r['doc_order']), reverse=True)[:3]})
            tok_stat[k] = {m: {'input_max': max(r['input_tokens'][m] for r in rows[k]),
                               'input_median': float(np.median([r['input_tokens'][m] for r in rows[k]])),
                               'docs_max': max(r['docs_tokens'][m] for r in rows[k]),
                               'headroom_min': a.ctx_limit - max(r['input_tokens'][m] for r in rows[k])} for m in toks}
        if over:
            rep_path = meta_path.replace('_meta.json', '_overlimit.json')
            with open(rep_path, 'w', encoding='utf-8') as f:
                json.dump({'ctx_limit': a.ctx_limit, 'max_new_tokens': a.max_new_tokens, 'over': over, 'stats': tok_stat},
                          f, ensure_ascii=False, indent=2)
            sys.exit(f'상한 초과 {len(over)}건(문맥·모델 단위) → 문맥 파일을 쓰지 않았다. {rep_path}를 보고 처리 규칙을 정할 것')
    elif not a.allow_draft:
        sys.exit('--no-tokens는 점검용(--allow-draft와 함께)만 허용. 확정 문맥은 input_tokens와 상한 확인이 필요하다')

    for k in a.k:
        write_jsonl(outs[k], rows[k])
        print(f'k={k}: {len(rows[k])}개 → {outs[k]}')
    meta = {
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'items': {a.items: file_sha256(a.items)}, 'n_items': len(items),
        'type_counts': dict(Counter(it['type'] for it in items)),
        'index': a.index, 'index_meta': R.meta,
        'cf_files': {p: file_sha256(p) for p in a.cf}, 'cf_rules': cf_rules,
        'rules': {'query': '질문 문장', 'fusion': f"RRF k={R.rrf_k}", 'topic': '같은 주제만',
                  'same_doc_cap': cap, 'cf_exclusion': '원래 값(숫자+단위) 포함 조항 + 문항별 정규식',
                  'order': 'sha256(seed|item_id|k) 시드로 무작위 배열', 'seed': a.seed},
        'stats': {'excluded_by_cf': stat['excluded_by_cf'],
                  'same_doc': {k: dict(v) for k, v in stat['same_doc'].items()},
                  'gold_position': {k: dict(sorted(v.items())) for k, v in stat['gold_position'].items()},
                  'tokens': tok_stat},
        'limit_check': {'ctx_limit': a.ctx_limit, 'max_new_tokens': a.max_new_tokens, 'budget': budget, 'passed': bool(toks)},
        'cf_review': review,
        'length_rule': a.length_rule, 'length_skipped': length_log,
        'note': ('input_tokens = 템플릿 후보 T1~T4를 각 모델 채팅 템플릿에 넣은 입력 토큰 수의 최댓값(input_tokens_by_template에 후보별 값). '
                 '템플릿 선택 후 실제 입력은 선택된 후보의 값과 같아야 하며 생성 때 n_in으로 다시 기록. docs_tokens는 문서 블록만의 토큰 수'),
        'tokenizers': {m: os.path.join(a.models_dir, f) for m, f in TOKENIZERS.items()} if toks else None,
        'packages': package_versions(['kiwipiepy', 'kiwipiepy_model', 'rank-bm25', 'sentence-transformers', 'transformers', 'torch', 'numpy']),
        'script_sha256': file_sha256(os.path.abspath(__file__)),
        'common_sha256': file_sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rag_common.py')),
    }
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print('요약:', meta_path)
    if tok_stat:
        print(f'입력 토큰 최댓값(상한 {a.ctx_limit}, 생성 몫 {a.max_new_tokens or "미정"}):',
              {k: {m: v['input_max'] for m, v in s.items()} for k, s in tok_stat.items()})
    if review:
        print(f'반사실 검토 필요 {len(review)}건 (원래 숫자가 방해 문서에 남음) → 요약 파일 cf_review')
        for r in review:
            print('  ', r['item_id'], r['clause_id'], r['기관'], '…', r['snippet'], '…')

if __name__ == '__main__':
    main()
