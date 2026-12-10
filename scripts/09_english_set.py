# 09_english_set.py — 영어 비교셋(번역 병렬셋 150문항) 조립 (2026-10-15, 결정 56·57)
# 입력
#   data\evalset\items_ko.jsonl            en_subset=true 150문항 (07b가 표시)
#   data\contexts\ko_k{3,5,10}.jsonl       한국어 문맥 (doc_order를 그대로 씀)
#   data\corpus\clauses.jsonl + data\counterfactual\CF_clauses_main.jsonl   조항 메타데이터(조번호·항·doc_id 등)
#   data\evalset\src\en_clauses_src.txt    번역 조항 "### clause_id" 블록 (Claude 번역)
#   data\evalset\src\en_items_src.tsv      번역 문항 (질문·정답·정답 키워드·반사실 원래 값)
#   data\evalset\src\en_names.json         기관·규정 영문명 고정 대응표 (공식 영문명 확인 안 함)
# 출력
#   data\corpus_en\clauses.jsonl           번역 조항 (text=영어, text_ko_sha256, org_en, regulation_en, label_en)
#   data\evalset\items_en.jsonl            영어 문항 (한국어 필드는 *_ko로 보존)
#   data\contexts\en_k{3,5,10}.jsonl       영어 문맥 (doc_order·gold_position은 한국어와 같음, 토큰 수는 영어 T1)
#   data\contexts\en_meta.json
# 점검 (하나라도 걸리면 아무 파일도 쓰지 않고 멈춤)
#   - 번역 조항 ID 집합 = 150문항 k=3/5/10 문맥 조항 합집합
#   - 한국어 원문의 숫자가 번역문에 모두 있음(천 단위 쉼표 무시, 영어 월 이름→숫자, "N만 원"→N0000, 숫자 1은 생략 허용)
#   - 번역문·영어 문항에 한글이 남지 않음
#   - 영어 질문에 기관 영문명이 있음
#   - 정답 키워드(첫 대안)가 영어 근거 조항에 있음(소문자, 공백·쉼표 제거, 하이픈 무시. 표 조항은 숫자만 맞아도 인정 — 한국어 07과 같은 원칙)
#   - 영어 입력 토큰(T1 영어판, 세 모델 채팅 템플릿) ≤ ctx_limit − max_new_tokens. 넘으면 en_overlimit.json만 쓰고 멈춤
import argparse, datetime, json, os, re, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import (load_jsonl, write_jsonl, file_sha256, load_clauses, render_docs, build_messages,
                        count_input_tokens, package_versions)
import hashlib

TOKENIZERS = {'qwen3': 'Qwen3-4B', 'exaone': 'EXAONE-3.5-2.4B', 'gemma3': 'gemma-3-4b-it'}
MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October',
          'November', 'December']
HANGUL = re.compile(r'[가-힣]')

def parse_blocks(path):
    d, cur, buf = {}, None, []
    with open(path, encoding='utf-8') as f:
        for l in f:
            m = re.match(r'^### (\S+)\s*$', l)
            if m:
                if cur:
                    d[cur] = ''.join(buf).strip('\n')
                assert m.group(1) not in d, f'번역 블록 중복 {m.group(1)}'
                cur, buf = m.group(1), []
            else:
                buf.append(l)
    if cur:
        d[cur] = ''.join(buf).strip('\n')
    return d

def nums(t, ko=False):
    if not ko:
        for i, mn in enumerate(MONTHS, 1):
            t = re.sub(r'\b' + mn + r'\b', f' {i} ', t)
    while re.search(r'\d,\d{3}', t):
        t = re.sub(r'(\d),(\d{3})', r'\1\2', t)
    if ko:
        t = re.sub(r'(\d+)만\s*원', lambda m: str(int(m.group(1)) * 10000) + '원', t)
    return Counter(re.findall(r'\d+(?:\.\d+)?', t))

def n(s):
    return re.sub(r'[\s,]', '', s.lower())

def nh(s):
    return n(s).replace('-', '')

LABEL = re.compile(r'^(Article \d+(?:-\d+)? \([^)]*\)|[\[<【]Appendix[^\]>】]*[\]>】])')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', default=r'data\evalset\items_ko.jsonl')
    ap.add_argument('--ko-contexts', default=r'data\contexts\ko_k{k}.jsonl')
    ap.add_argument('--corpus', default=r'data\corpus')
    ap.add_argument('--cf', default=r'data\counterfactual\CF_clauses_main.jsonl')
    ap.add_argument('--src-clauses', default=r'data\evalset\src\en_clauses_src.txt')
    ap.add_argument('--src-items', default=r'data\evalset\src\en_items_src.tsv')
    ap.add_argument('--names', default=r'data\evalset\src\en_names.json')
    ap.add_argument('--out-corpus', default=r'data\corpus_en\clauses.jsonl')
    ap.add_argument('--out-items', default=r'data\evalset\items_en.jsonl')
    ap.add_argument('--out-contexts', default=r'data\contexts\en_k{k}.jsonl')
    ap.add_argument('--k', nargs='+', type=int, default=[3, 5, 10])
    ap.add_argument('--models-dir', default=r'C:\labex\models')
    ap.add_argument('--ctx-limit', type=int, default=8192)
    ap.add_argument('--max-new-tokens', type=int, default=1024)
    ap.add_argument('--no-tokens', action='store_true', help='점검용: 토큰 수 계산 생략(파일은 쓰지 않음)')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()

    outs = [a.out_corpus, a.out_items] + [a.out_contexts.format(k=k) for k in a.k]
    meta_path = os.path.join(os.path.dirname(a.out_contexts.format(k=0)), 'en_meta.json')
    if not a.overwrite and not a.no_tokens:
        ex = [p for p in outs + [meta_path] if os.path.exists(p)]
        if ex:
            sys.exit(f'이미 있음(--overwrite 필요): {ex}')

    items_all = load_jsonl(a.items)
    items = [x for x in items_all if x.get('en_subset')]
    tc = Counter(x['type'] for x in items)
    assert len(items) == 150 and tc == Counter({'general': 120, 'counterfactual': 15, 'no_answer': 15}), tc
    ids = {x['item_id'] for x in items}
    C = load_clauses([a.corpus], [a.cf])
    ctx = {k: [r for r in load_jsonl(a.ko_contexts.format(k=k)) if r['item_id'] in ids] for k in a.k}
    for k in a.k:
        assert len(ctx[k]) == 150, (k, len(ctx[k]))
    need = sorted({c for k in a.k for r in ctx[k] for c in r['doc_order']} |
                  {c for x in items for c in (x.get('gold_clause_ids') or [])})
    names = json.load(open(a.names, encoding='utf-8'))
    EN = parse_blocks(a.src_clauses)

    errs = []
    if set(EN) != set(need):
        errs.append(f'번역 조항 ID 불일치: 빠짐 {sorted(set(need) - set(EN))[:10]}, 남음 {sorted(set(EN) - set(need))[:10]}')
    for cid in need:
        if cid not in EN:
            continue
        miss = nums(C[cid]['text'], ko=True) - nums(EN[cid])
        miss.pop('1', None)
        if miss:
            errs.append(f'{cid}: 번역문에 없는 숫자 {dict(miss)}')
        if HANGUL.search(EN[cid]):
            errs.append(f'{cid}: 한글 남음 {HANGUL.findall(EN[cid])[:5]}')

    # 번역 조항 레코드
    corpus_en = []
    for cid in need:
        if cid not in EN:
            continue
        c = C[cid]
        m = LABEL.match(EN[cid])
        rec = {k: v for k, v in c.items() if k not in ('text', 'text_raw')}
        rec.update({'clause_id': cid, 'lang': 'en', 'text': EN[cid],
                    'text_ko_sha256': hashlib.sha256(c['text'].encode('utf-8')).hexdigest(),
                    'org_en': names['org'][c['기관']], 'regulation_en': names['reg'][c['doc_id']],
                    'label_en': m.group(1) if m else None, 'translator': 'claude', 'review': '미검수'})
        corpus_en.append(rec)
    CE = {r['clause_id']: r for r in corpus_en}

    # 문항
    src = {}
    with open(a.src_items, encoding='utf-8') as f:
        head = f.readline().rstrip('\n').split('\t')
        for l in f:
            if l.strip():
                r = dict(zip(head, l.rstrip('\n').split('\t')))
                src[r['item_id']] = r
    if set(src) != ids:
        errs.append(f'번역 문항 ID 불일치: {sorted(ids ^ set(src))[:10]}')
    items_en = []
    for x in items:
        s = src.get(x['item_id'])
        if not s:
            continue
        alts = json.loads(s['answer_norm_en'])
        org = names['org'][x['기관']]
        if HANGUL.search(s['question_en'] + s['answer_en'] + s['answer_norm_en'] + s.get('original_answer_en', '')):
            errs.append(f"{x['item_id']}: 영어 문항에 한글")
        if org not in s['question_en']:
            errs.append(f"{x['item_id']}: 질문에 기관 영문명 없음 ({org})")
        am = [t for t in alts[0] if n(t) not in n(s['answer_en']) and nh(t) not in nh(s['answer_en'])]
        if am:
            errs.append(f"{x['item_id']}: 정답 키워드가 정답 문장에 없음 {am}")
        gold = x.get('gold_clause_ids') or []
        if x['type'] != 'no_answer' and all(g in CE for g in gold):
            t = ' '.join(CE[g]['text'] for g in gold)
            tab = any(re.search(r'-T\d', g) for g in gold)
            miss = [k for k in alts[0] if n(k) not in n(t) and nh(k) not in nh(t)
                    and not (tab and re.sub(r'[^0-9.]', '', k) and re.sub(r'[^0-9.]', '', k) in n(t))]
            if miss:
                errs.append(f"{x['item_id']}: 정답 키워드가 영어 근거 조항에 없음 {miss}")
        if x['type'] == 'no_answer' and alts != [['notinthedocuments']]:
            errs.append(f"{x['item_id']}: 정답 없음 문항의 키워드는 notinthedocuments")
        if x['type'] == 'counterfactual' and not s.get('original_answer_en'):
            errs.append(f"{x['item_id']}: 반사실 원래 값 영어 없음")
        y = dict(x)
        for k in ('question', 'answer', 'answer_norm', 'gold_label', 'original_answer', 'cf_answer'):
            if k in x:
                y[k + '_ko'] = x[k]
        y.update({'lang': 'en', 'question': s['question_en'], 'answer': s['answer_en'], 'answer_norm': alts,
                  'gold_label': ' / '.join(CE[g]['label_en'] or g for g in gold if g in CE) or None,
                  'org_en': org, 'translator': 'claude', 'review': '미검수'})
        if x['type'] == 'counterfactual':
            y.update({'original_answer': s['original_answer_en'],
                      'original_answer_norm': json.loads(s['original_answer_norm_en']), 'cf_answer': s['answer_en']})
        items_en.append(y)

    if errs:
        print(f'점검 실패 {len(errs)}건 — 아무 파일도 쓰지 않음')
        for e in errs[:60]:
            print(' ', e)
        sys.exit(1)
    print(f'점검 통과: 번역 조항 {len(corpus_en)}개, 문항 {len(items_en)}개')
    if a.no_tokens:
        print('--no-tokens: 토큰 수 계산 없이 종료(파일 안 씀)')
        return

    from transformers import AutoTokenizer
    toks = {m: AutoTokenizer.from_pretrained(os.path.join(a.models_dir, f), trust_remote_code=(m == 'exaone'))
            for m, f in TOKENIZERS.items()}
    budget = a.ctx_limit - a.max_new_tokens
    IE = {y['item_id']: y for y in items_en}
    rows, over, stat = {k: [] for k in a.k}, [], {}
    for k in a.k:
        for r in ctx[k]:
            y = IE[r['item_id']]
            block = render_docs([CE[c] for c in r['doc_order']], lang='en')
            inp = {m: count_input_tokens(t, m, build_messages('T1', m, block, y['question'], lang='en')) for m, t in toks.items()}
            dt = {m: len(t(block, add_special_tokens=False)['input_ids']) for m, t in toks.items()}
            row = {kk: v for kk, v in r.items() if kk not in ('docs_tokens', 'input_tokens', 'input_tokens_by_template')}
            row.update({'context_id': r['context_id'] + '_en', 'context_id_ko': r['context_id'], 'lang': 'en',
                        'docs_tokens': dt, 'input_tokens': inp, 'input_tokens_ko_T1':
                        {m: r['input_tokens_by_template'][m]['T1'] for m in toks}})
            rows[k].append(row)
            for m, v in inp.items():
                if v > budget:
                    over.append({'context_id': row['context_id'], 'model': m, 'input_tokens': v, 'budget': budget})
        stat[k] = {m: {'input_max': max(r['input_tokens'][m] for r in rows[k]),
                       'input_median': sorted(r['input_tokens'][m] for r in rows[k])[len(rows[k]) // 2],
                       'ratio_en_ko_median': sorted(r['input_tokens'][m] / r['input_tokens_ko_T1'][m] for r in rows[k])[len(rows[k]) // 2]}
                   for m in toks}
    if over:
        p = meta_path.replace('en_meta.json', 'en_overlimit.json')
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'budget': budget, 'over': over, 'stats': stat}, f, ensure_ascii=False, indent=2)
        sys.exit(f'영어 입력 상한 초과 {len(over)}건 → 파일을 쓰지 않음. {p} 확인 후 처리 규칙을 정할 것')

    write_jsonl(a.out_corpus, corpus_en)
    write_jsonl(a.out_items, items_en)
    for k in a.k:
        write_jsonl(a.out_contexts.format(k=k), rows[k])
        print(f'k={k}: {len(rows[k])}개 → {a.out_contexts.format(k=k)}')
    meta = {
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'decisions': ['56 번역 병렬셋 120/15/15', '57 T1 영어판·인용 형식·정규화'],
        'inputs': {p: file_sha256(p) for p in [a.items, a.cf, os.path.join(a.corpus, 'clauses.jsonl'), a.src_clauses,
                                              a.src_items, a.names] + [a.ko_contexts.format(k=k) for k in a.k]},
        'n_clauses_en': len(corpus_en), 'n_items': len(items_en), 'type_counts': dict(Counter(y['type'] for y in items_en)),
        'doc_order': '한국어 문맥과 같음(context_id_ko)', 'template': 'T1 영어판(rag_common.TPL_I_EN)',
        'limit_check': {'ctx_limit': a.ctx_limit, 'max_new_tokens': a.max_new_tokens, 'budget': budget, 'passed': True},
        'tokens': stat,
        'answer_match': '소문자·공백·쉼표 제거, 하이픈 무시 부분 일치(대안 중 하나의 키워드가 모두 있으면 정답) — 채점 스크립트에서 같은 규칙',
        'translation': {'translator': 'claude', 'review': '미검수(사용자 수치·조항 번호·정답 키워드 대조 예정)',
                        'names': '기관·규정 영문명은 고정 대응표, 공식 영문명 확인 안 함'},
        'tokenizers': {m: os.path.join(a.models_dir, f) for m, f in TOKENIZERS.items()},
        'packages': package_versions(['transformers', 'tokenizers']),
        'script_sha256': file_sha256(os.path.abspath(__file__)),
        'common_sha256': file_sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rag_common.py')),
    }
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print('요약:', meta_path)
    print('영어 입력 토큰 최댓값(상한', budget, '):', {k: {m: v['input_max'] for m, v in s.items()} for k, s in stat.items()})
    print('영어/한국어 T1 입력 토큰 비(중앙값):', {k: {m: round(v['ratio_en_ko_median'], 2) for m, v in s.items()} for k, s in stat.items()})

if __name__ == '__main__':
    main()
