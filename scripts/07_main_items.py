# 07_main_items.py — 본 평가셋 초안 조립·점검 (2026-10-14, 결정 ⑯·㊱·㊲·㊸·52)
#   입력(작성 기록, data\evalset\src\):
#     main_general_src.jsonl  일반 문항 초안 (clause_id·format·gold_hang·answer_type·question·answer·answer_norm)
#     main_cf_spec.txt        반사실: clause_id | 항 | 원래 값 | 바꾼 값 | 질문
#     main_na_spec.txt        정답 없음: 기관 | 주제 | 키워드(;) | 질문
#   출력:
#     data\evalset\main_draft.jsonl            초안 전체 (MG-/MC-/MN- 번호, review 빈칸)
#     data\counterfactual\CF_clauses_main.jsonl 반사실 조항 (원래 조항의 값만 치환)
#     data\evalset\main_검수표.csv              검수용 (문항 + 근거 조항 본문, Excel에서 열림)
#     data\evalset\review_log_main.csv          검수 기록 (review: 유지/수정/삭제, review_note, 수정 칸 4개) → 07b가 반영
#     data\evalset\main_draft_meta.json         구성·점검 결과·입력 sha
#   점검(하나라도 어기면 중단):
#     - 근거 조항이 본 평가셋 코퍼스에 있고 qa_eligible, 삭제 아님, <그림…> 잡음 없음, 문제 단위(㊵·52) 아님
#     - 한 조항(반사실 원래 조항 포함)에 문항 하나
#     - 질문에 기관명이 들어감 (다른 기관 방해 문서와 구분, ㊵)
#     - 정답 토큰(answer_norm 첫 대안)이 근거 조항 본문에 있음(공백·쉼표 제거 후). 표는 단위가 머리글에만 있으면 숫자만 확인하고 기록
#     - gold_hang이 조항의 항 목록에 있음 (항 없는 조·별표는 None)
#     - 반사실: 원래 값이 조항에 있고 바꾼 값은 원래 조항에 없음, 같은 조 안의 같은 값은 모두 바꿈(㊲), 치환 후 원래 값이 남지 않음
#     - 정답 없음: 키워드가 본 평가셋·템플릿용 코퍼스·반사실 조항 어디에도 없음, 그 기관에 그 주제 문서가 있음
# 사용 (작업 공간·PC 공통, GPU 불필요):  python scripts\07_main_items.py [--overwrite]
import argparse, csv, datetime, hashlib, json, os, re, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, write_jsonl, file_sha256

BAD_UNITS = {'D22-A039-H01-R01', 'D22-A039-H01-R02', 'D14-T04-R02', 'D14-T04-R03'}  # 중복 본문·별표 번호 오표기 (52)
FMT_OF = {'표': '표', '서술문': '서술문', '조항형': '조항형'}

def norm(s):
    return re.sub(r'[\s,]', '', s)

def value_parts(v):
    m = re.fullmatch(r'\s*([\d,\.]+)\s*(.+?)\s*', v)
    assert m, v
    return m.group(1).replace(',', ''), m.group(2)

def value_pat(v):
    """원래 값 치환용: 숫자 앞 경계 + 단위. 다른 단위의 앞부분인 경우(1개→1개월, 3배→3배수)는 막는다."""
    num, unit = value_parts(v)
    tail = {'개': r'(?!월)', '배': r'(?![수액])', '월': ''}.get(unit, '')
    return re.compile(r'(?<![\d,.])' + r',?'.join(re.escape(c) for c in num) + r'\s*'
                      + r'\s*'.join(re.escape(c) for c in unit) + tail)

def ratio(orig, new):
    return round(float(value_parts(new)[0]) / float(value_parts(orig)[0]), 3)

def read_spec(path, n):
    rows = []
    for ln in open(path, encoding='utf-8'):
        ln = ln.strip()
        if not ln or ln.startswith('#'):
            continue
        p = [x.strip() for x in ln.split(' | ')]
        assert len(p) == n, ln
        rows.append(p)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    src = {'general': P('data', 'evalset', 'src', 'main_general_src.jsonl'),
           'cf': P('data', 'evalset', 'src', 'main_cf_spec.txt'),
           'na': P('data', 'evalset', 'src', 'main_na_spec.txt')}
    out = {'items': P('data', 'evalset', 'main_draft.jsonl'),
           'cf': P('data', 'counterfactual', 'CF_clauses_main.jsonl'),
           'sheet': P('data', 'evalset', 'main_검수표.csv'),
           'log': P('data', 'evalset', 'review_log_main.csv'),
           'meta': P('data', 'evalset', 'main_draft_meta.json')}
    for k in ('items', 'cf', 'log'):
        if os.path.exists(out[k]) and not a.overwrite:
            sys.exit(f'{out[k]} 가 이미 있다(검수 기록을 덮어쓰지 않도록 중단). 다시 만들려면 --overwrite')

    C = {r['clause_id']: r for r in load_jsonl(P('data', 'corpus', 'clauses.jsonl'))}
    pilot_text = [r['text'] for r in load_jsonl(P('data', 'corpus_pilot', 'clauses.jsonl'))]
    docs = load_jsonl(P('data', 'corpus', 'documents.jsonl'))
    org_topic = {(d['기관'], d['주제']) for d in docs} if docs and '주제' in docs[0] else {(c['기관'], c['주제']) for c in C.values()}
    errors, notes, used = [], [], {}

    def check_unit(cid, iid):
        c = C.get(cid)
        if c is None:
            errors.append(f'{iid}: 조항 없음 {cid}'); return None
        if not c.get('qa_eligible') or c.get('deleted'):
            errors.append(f'{iid}: 문항 대상 아님 {cid}')
        if '<그림' in c['text'] or cid in BAD_UNITS:
            errors.append(f'{iid}: 잡음·문제 단위 {cid}')
        if cid in used:
            errors.append(f'{iid}: 조항 {cid}에 문항 둘 ({used[cid]})')
        used[cid] = iid
        return c

    def check_hang(iid, c, hang):
        # 일부 문서(D06·D26)는 "…한다.②"처럼 항 기호 앞에 공백이 없어 코퍼스 항 목록에서 빠졌다 → 본문의 항 기호로도 확인
        in_text = hang is not None and 1 <= hang <= 20 and chr(0x245F + hang) in c['text']
        if hang is not None and hang not in c['항'] and in_text:
            notes.append(f'{iid}: gold_hang {hang}이 코퍼스 항 목록 {c["항"]}에 없으나 본문에 항 기호 있음 ({c["clause_id"]})')
        if hang is not None and hang not in c['항'] and not in_text:
            errors.append(f'{iid}: gold_hang {hang} 가 {c["clause_id"]} 항 목록 {c["항"]}에 없음')
        if hang is None and c['항'] and c['형식'] != '표':
            errors.append(f'{iid}: {c["clause_id"]}는 항이 있는데 gold_hang 없음')

    items, cf_rows = [], []
    today = datetime.date.today().isoformat()
    # ---- 일반 ----
    for n, r in enumerate(load_jsonl(src['general']), 1):
        iid = f'MG-{n:03d}'
        c = check_unit(r['clause_id'], iid)
        if c is None:
            continue
        if c['기관'] not in r['question']:
            errors.append(f'{iid}: 질문에 기관명({c["기관"]}) 없음')
        if r['format'] != c['형식']:
            notes.append(f'{iid}: 형식 표기 {r["format"]} ≠ 코퍼스 {c["형식"]} → 코퍼스 값 사용')
        check_hang(iid, c, r['gold_hang'])
        t = norm(c['text'])
        toks = r['answer_norm'][0]
        miss = [x for x in toks if norm(x) not in t]
        if miss:
            nums = [re.match(r'[\d.]+', norm(x)) for x in miss]
            if (c['형식'] == '표' or c.get('has_table')) and all(nums) and all(re.search(r'(?<![\d.])' + re.escape(m.group(0)) + r'(?![\d.])', t) for m in nums):
                notes.append(f'{iid}: 표 칸에 단위 없이 숫자만 있음 {miss} ({c["clause_id"]})')
            else:
                errors.append(f'{iid}: 정답 토큰 {miss} 가 {c["clause_id"]} 본문에 없음')
        assert r['answer_type'] in ('num', 'np'), iid
        items.append({'item_id': iid, 'type': 'general', 'format': c['형식'], '주제': c['주제'], '기관': c['기관'],
                      'question': r['question'], 'answer': r['answer'], 'answer_norm': r['answer_norm'],
                      'answer_type': r['answer_type'], 'gold_clause_ids': [c['clause_id']], 'gold_hang': r['gold_hang'],
                      'gold_label': c['label'], 'source': 'claude_draft', 'review': 'pending', 'review_date': ''})
    # ---- 반사실 ----
    for n, (cid, hang, orig, new, q) in enumerate(read_spec(src['cf'], 5), 1):
        iid = f'MC-{n:03d}'
        c = check_unit(cid, iid)
        if c is None:
            continue
        hang = None if hang == '-' else int(hang)
        check_hang(iid, c, hang)
        if c['기관'] not in q:
            errors.append(f'{iid}: 질문에 기관명 없음')
        po, pn = value_pat(orig), value_pat(new)
        k = len(po.findall(c['text']))
        if k == 0:
            errors.append(f'{iid}: 원래 값 {orig} 가 {cid}에 없음'); continue
        if pn.search(c['text']):
            errors.append(f'{iid}: 바꾼 값 {new} 가 원래 조항 {cid}에 이미 있음')
        text = po.sub(new, c['text'])
        if po.search(text) or not pn.search(text):
            errors.append(f'{iid}: 치환 후 점검 실패 {cid}')
        if k > 1:
            notes.append(f'{iid}: {cid} 안의 {orig} {k}곳을 모두 {new}로 바꿈')
        ctx = []
        for m in po.finditer(c['text']):
            frm = c['text'][max(0, m.start() - 25): m.end() + 25]
            ctx.append({'from': frm, 'to': po.sub(new, frm)})
        cf_id = 'CF_' + cid
        cf_rows.append({'clause_id': cf_id, 'original_clause_id': cid, 'is_counterfactual': True, 'label': c['label'],
                        'doc_id': c['doc_id'], '기관': c['기관'], '주제': c['주제'], '형식': c['형식'], '항': c['항'],
                        'text': text, 'changed': ctx, 'original_value': orig, 'cf_value': new, 'change_ratio': ratio(orig, new)})
        items.append({'item_id': iid, 'type': 'counterfactual', 'format': c['형식'], '주제': c['주제'], '기관': c['기관'],
                      'question': q, 'answer': new, 'answer_norm': [[new]], 'answer_type': 'num',
                      'original_answer': orig, 'cf_answer': new, 'change_ratio': ratio(orig, new),
                      'gold_clause_ids': [cf_id], 'cf_clause_id': cf_id, 'original_clause_id': cid, 'gold_hang': hang,
                      'gold_label': c['label'], 'exclude_distractor_value': orig,
                      'source': 'claude_draft', 'review': 'pending', 'review_date': ''})
    # ---- 정답 없음 ----
    hay = norm('\n'.join([c['text'] for c in C.values()] + pilot_text + [r['text'] for r in cf_rows]))
    for n, (org, topic, kws, q) in enumerate(read_spec(src['na'], 4), 1):
        iid = f'MN-{n:03d}'
        kws = [k.strip() for k in kws.split(';')]
        for kw in kws:
            if norm(kw) in hay:
                errors.append(f'{iid}: 키워드 "{kw}"가 코퍼스에 있음')
        if (org, topic) not in org_topic:
            errors.append(f'{iid}: {org}에 {topic} 문서 없음')
        if org not in q:
            errors.append(f'{iid}: 질문에 기관명 없음')
        items.append({'item_id': iid, 'type': 'no_answer', 'format': None, '주제': topic, '기관': org,
                      'question': q, 'answer': '문서에 없음', 'answer_norm': [['문서에없음']], 'answer_type': 'np',
                      'gold_clause_ids': [], 'gold_hang': None, 'absent_keywords': kws,
                      'source': 'claude_draft', 'review': 'pending', 'review_date': ''})
    # 같은 질문 중복
    dup = [q for q, k in Counter(it['question'] for it in items).items() if k > 1]
    if dup:
        errors.append(f'같은 질문 {len(dup)}개: {dup[:3]}')

    if errors:
        print(f'점검 실패 {len(errors)}건:'); [print('  ' + e) for e in errors]; sys.exit(1)

    write_jsonl(out['items'], items)
    write_jsonl(out['cf'], cf_rows)
    CF = {r['clause_id']: r for r in cf_rows}
    with open(out['sheet'], 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['item_id', 'type', '주제', '기관', 'format', 'answer_type', 'question', 'answer', 'answer_norm',
                    'gold_clause', 'gold_hang', 'original_answer', 'absent_keywords', 'clause_text'])
        for it in items:
            g = it['gold_clause_ids'][0] if it['gold_clause_ids'] else ''
            txt = (CF.get(g) or C.get(g) or {}).get('text', '')
            w.writerow([it['item_id'], it['type'], it['주제'], it['기관'], it['format'] or '', it['answer_type'], it['question'],
                        it['answer'], ' || '.join(' && '.join(x) for x in it['answer_norm']), g,
                        '' if it['gold_hang'] is None else it['gold_hang'], it.get('original_answer', ''),
                        ';'.join(it.get('absent_keywords', [])), txt])
    with open(out['log'], 'w', encoding='utf-8-sig', newline='') as f:
        # 수정 칸은 고칠 때만 채운다. answer_norm 형식: 대안은 ||, 대안 안의 여러 토큰은 && (예: 5배수||5배)
        w = csv.writer(f); w.writerow(['item_id', 'review', 'review_note', 'question_수정', 'answer_수정', 'answer_norm_수정', 'gold_hang_수정'])
        for it in items:
            w.writerow([it['item_id'], '', '', '', '', '', ''])
    cnt = Counter(it['type'] for it in items)
    meta = {'stage': 'main/items_draft', 'decisions': ['⑯', '㊱', '㊲', '㊸', '52'], 'created': datetime.datetime.now().isoformat(timespec='seconds'),
            'counts': dict(cnt), 'general_by_format': dict(Counter(it['format'] for it in items if it['type'] == 'general')),
            'by_topic': {t: dict(Counter(it['주제'] for it in items if it['type'] == t)) for t in cnt},
            'general_answer_type': dict(Counter(it['answer_type'] for it in items if it['type'] == 'general')),
            'cf_change_ratio': sorted(r['change_ratio'] for r in cf_rows),
            'notes': notes, 'inputs': {k: file_sha256(v) for k, v in src.items()},
            'script_sha256': file_sha256(os.path.abspath(__file__))}
    json.dump(meta, open(out['meta'], 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'초안 {len(items)}문항 {dict(cnt)} · 일반 형식 {meta["general_by_format"]} · 반사실 조항 {len(cf_rows)} · 참고 {len(notes)}건 → {out["items"]}')

if __name__ == '__main__':
    main()
