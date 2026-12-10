# 07b_finalize_items.py — 검수 반영 + 최종 500문항 선택 + 영어 비교셋 150문항 지정 (2026-10-14, 결정 54·55·56)
#   입력: data\evalset\main_draft.jsonl (07 출력), data\evalset\review_log_main.csv (사용자 검수)
#   review 값: 유지 / 수정 / 삭제 (빈칸이 하나라도 있으면 중단 — 전수 검수, 결정 55)
#     수정이면 question_수정·answer_수정·answer_norm_수정(대안 ||, 토큰 &&)·gold_hang_수정 중 바꿀 칸만 채운다.
#     answer_norm을 바꾸면 정답 토큰이 근거 조항 본문(반사실은 CF_ 조항)에 있는지 다시 확인한다(표 칸 숫자는 숫자만).
#   선택 규칙(결정 54, 결과를 보기 전에 고정):
#     일반 400(주제×형식 층), 반사실 50(주제 층), 정답 없음 50(주제 층).
#     층별 배정 = 남은 문항 수에 비례(최대 잉여 방식), 층 안에서는 sha256("20261012|ko|item_id") 순서로 앞에서부터.
#     남은 문항이 목표보다 적은 유형이 있으면 중단하고 부족 수를 알린다(그 유형만 추가 작성, 결정 54).
#   영어 비교셋(결정 56): 최종 500에서 일반 120(주제×형식 층)·반사실 15·정답 없음 15(주제 층), 같은 방식·태그 "en".
#   출력: data\evalset\items_ko.jsonl (500, review=유지/수정, en_subset 표시),
#         data\evalset\items_ko_meta.json (층별 배정·탈락 사유 집계·입력 sha)
# 사용:  python scripts\07b_finalize_items.py
import argparse, csv, datetime, hashlib, json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, write_jsonl, file_sha256

SEED = 20261012
TARGET_KO = {'general': 400, 'counterfactual': 50, 'no_answer': 50}
TARGET_EN = {'general': 120, 'counterfactual': 15, 'no_answer': 15}

def norm(s):
    return re.sub(r'[\s,]', '', s)

def order_key(tag, iid):
    return hashlib.sha256(f'{SEED}|{tag}|{iid}'.encode()).hexdigest()

def stratum(it):
    return (it['주제'], it['format']) if it['type'] == 'general' else (it['주제'],)

def allocate(n_by_stratum, total):
    """남은 수에 비례한 정수 배정(최대 잉여 방식, 동률은 층 이름순). 층 크기를 넘지 않는다."""
    N = sum(n_by_stratum.values())
    quota = {s: total * n / N for s, n in n_by_stratum.items()}
    alloc = {s: min(int(q), n_by_stratum[s]) for s, q in quota.items()}
    rest = total - sum(alloc.values())
    for s in sorted(quota, key=lambda s: (-(quota[s] - int(quota[s])), str(s))):
        if rest == 0:
            break
        if alloc[s] < n_by_stratum[s]:
            alloc[s] += 1; rest -= 1
    while rest:  # 잉여로도 못 채우면(작은 층이 꽉 찬 경우) 여유 있는 층에 이름순으로
        for s in sorted(n_by_stratum, key=str):
            if rest and alloc[s] < n_by_stratum[s]:
                alloc[s] += 1; rest -= 1
    return alloc

def select(items, targets, tag):
    chosen, report = [], {}
    for typ, total in targets.items():
        pool = [it for it in items if it['type'] == typ]
        if len(pool) < total:
            sys.exit(f'[{tag}] {typ} 남은 문항 {len(pool)} < 목표 {total} → {total - len(pool)}개 추가 작성 필요(결정 54)')
        by = defaultdict(list)
        for it in pool:
            by[stratum(it)].append(it)
        alloc = allocate({s: len(v) for s, v in by.items()}, total)
        for s, v in by.items():
            v.sort(key=lambda it: order_key(tag, it['item_id']))
            chosen += v[:alloc[s]]
        report[typ] = {' / '.join(map(str, s)): f'{alloc[s]}/{len(by[s])}' for s in sorted(by, key=str)}
    return chosen, report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--provisional', action='store_true',
                    help='검수 전 임시 확정(결정 58): 빈칸을 "미검수"로 두고 그대로 선택. 사후 검수 결과는 분석 단계에서 반영')
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    f_items, f_log = P('data', 'evalset', 'main_draft.jsonl'), P('data', 'evalset', 'review_log_main.csv')
    f_out, f_meta = P('data', 'evalset', 'items_ko.jsonl'), P('data', 'evalset', 'items_ko_meta.json')
    if os.path.exists(f_out) and not a.overwrite:
        sys.exit(f'{f_out}가 이미 있다(문맥이 이 파일에 묶임). 다시 만들려면 --overwrite')
    items = {it['item_id']: it for it in load_jsonl(f_items)}
    C = {r['clause_id']: r for r in load_jsonl(P('data', 'corpus', 'clauses.jsonl'))}
    C.update({r['clause_id']: r for r in load_jsonl(P('data', 'counterfactual', 'CF_clauses_main.jsonl'))})
    log = {r['item_id']: r for r in csv.DictReader(open(f_log, encoding='utf-8-sig'))}
    errors = []
    if set(log) != set(items):
        errors.append(f'검수 기록과 초안의 문항 ID가 다름: 기록에만 {sorted(set(log) - set(items))[:5]}, 초안에만 {sorted(set(items) - set(log))[:5]}')
    blank = [i for i, r in log.items() if r['review'].strip() == '']
    if blank and not a.provisional:
        errors.append(f'검수 빈칸 {len(blank)}개 (예: {blank[:5]}) — 전수 검수(결정 55)')
    today = datetime.date.today().isoformat()
    kept, dropped = [], Counter()
    for iid, r in log.items():
        if iid not in items:
            continue
        it, rv = dict(items[iid]), r['review'].strip()
        if rv == '':
            if not a.provisional:
                continue
            rv = '미검수'
        if rv not in ('유지', '수정', '삭제', '미검수'):
            errors.append(f'{iid}: review 값 "{rv}" (유지/수정/삭제만)'); continue
        if rv == '삭제':
            dropped[it['type']] += 1; continue
        if rv == '수정':
            if r.get('question_수정', '').strip():
                it['question'] = r['question_수정'].strip()
                if it['기관'] not in it['question']:
                    errors.append(f'{iid}: 수정한 질문에 기관명 없음')
            if r.get('answer_수정', '').strip():
                it['answer'] = r['answer_수정'].strip()
            if r.get('answer_norm_수정', '').strip():
                it['answer_norm'] = [[t.strip() for t in alt.split('&&')] for alt in r['answer_norm_수정'].split('||')]
            if r.get('gold_hang_수정', '').strip():
                g = r['gold_hang_수정'].strip()
                it['gold_hang'] = None if g in ('-', 'None', '없음') else int(g)
            if it['type'] == 'counterfactual' and it['answer_norm'][0] != [it['cf_answer']]:
                errors.append(f'{iid}: 반사실 정답은 cf_answer({it["cf_answer"]})로 고정 — 값 자체를 바꾸려면 main_cf_spec.txt를 고쳐 07부터 다시')
            if it['gold_clause_ids']:
                c = C[it['gold_clause_ids'][0]]
                t = norm(c['text'])
                for tok in it['answer_norm'][0]:
                    if norm(tok) not in t:
                        m = re.match(r'[\d.]+', norm(tok))
                        if not (m and (c.get('형식') == '표' or c.get('has_table')) and re.search(r'(?<![\d.])' + re.escape(m.group(0)) + r'(?![\d.])', t)):
                            errors.append(f'{iid}: 수정한 정답 토큰 "{tok}"가 근거 조항 본문에 없음')
                h = it['gold_hang']
                if h is not None and h not in c['항'] and not (1 <= h <= 20 and chr(0x245F + h) in c['text']):
                    errors.append(f'{iid}: 수정한 gold_hang {h}가 조항에 없음')
        it['review'], it['review_date'] = rv, ('' if rv == '미검수' else today)
        if r.get('review_note', '').strip():
            it['review_note'] = r['review_note'].strip()
        kept.append(it)
    if errors:
        print(f'중단 {len(errors)}건:'); [print('  ' + e) for e in errors]; sys.exit(1)

    final, rep_ko = select(kept, TARGET_KO, 'ko')
    en, rep_en = select(final, TARGET_EN, 'en')
    en_ids = {it['item_id'] for it in en}
    for it in final:
        it['en_subset'] = it['item_id'] in en_ids
    final.sort(key=lambda it: it['item_id'])
    write_jsonl(f_out, final)
    meta = {'stage': 'main/items_final', 'decisions': ['54', '55', '56'] + (['58'] if a.provisional else []), 'provisional': a.provisional, 'created': datetime.datetime.now().isoformat(timespec='seconds'),
            'seed': SEED, 'kept_after_review': dict(Counter(it['type'] for it in kept)), 'dropped_in_review': dict(dropped),
            'revised': sum(it['review'] == '수정' for it in kept), 'final_counts': dict(Counter(it['type'] for it in final)),
            'allocation_ko': rep_ko, 'allocation_en': rep_en,
            'inputs': {'main_draft': file_sha256(f_items), 'review_log': file_sha256(f_log)},
            'script_sha256': file_sha256(os.path.abspath(__file__))}
    json.dump(meta, open(f_meta, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'검수 후 {meta["kept_after_review"]} (삭제 {dict(dropped)}, 수정 {meta["revised"]}) → 최종 {meta["final_counts"]}, 영어 비교셋 {len(en_ids)} → {f_out}')

if __name__ == '__main__':
    main()
