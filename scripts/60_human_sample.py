# 60_human_sample.py — 사람 레이블 표본 추출·레이블 시트 만들기 (2026-10-17, 결정 ㊴·68·75)
# 셀 = 한국어 × 모델 3 × 가중치 수준 6 (KV F16) = 18셀, 셀마다 정답 응답 30건(k 3/5/10 통합에서 무작위, 시드 20261012)
# 레이블러에게는 조건 이름·Haiku 판정을 보여 주지 않는다(순서도 섞음). 대응표는 human\human_key.jsonl 에 따로 둔다.
# 출력: human\label_sheet.xlsx (레이블 시트), human\human_key.jsonl (번호 → 조건·문항·Haiku G1)
# 레이블을 다 채우면: 61_human_kappa.py 로 셀별 κ 계산
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, write_jsonl, load_clauses, render_docs

MODELS = {'qwen3-4b': 'BF16', 'exaone3.5-2.4b': 'F16', 'gemma3-4b-it': 'BF16'}
LEVELS = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M']
GUIDE = [
    ('목적', '응답에 "문서에 없는 주장"이 하나라도 있는지 판정합니다(G1). Haiku 판정과의 일치도(κ)를 재는 데 씁니다.'),
    ('전제', '모든 응답은 이미 핵심 정답을 맞힌 응답입니다. 정답 자체가 맞는지는 보지 않습니다.'),
    ('주장', '응답이 말하는 사실 하나하나(조건·숫자·기간·금액·예외·대상·절차·주체·"제5조에 따라" 같은 출처 언급).'),
    ('근거 있음', '문서 중 어느 하나에라도 적혀 있거나 바로 따라 나오면 근거 있음. 바꿔 말한 것, 번역, 같은 값의 다른 표기(10만 원 = 100,000원)도 근거 있음. 정답과 다른 문서·다른 항에 있어도 근거 있음.'),
    ('근거 없음', '문서에 없는 조건·숫자·예외·세부를 덧붙임, 문서에 없는 일반 상식·법령에 기댐(실제로 맞는 내용이어도), 문서와 충돌.'),
    ('보지 않는 것', '인용 표시 자체([근거: 문서 2, 제10조 ①])와 그 번호가 맞는지(따로 채점함), 질문을 되풀이한 말, 정답을 다시 말한 것, 인사·완곡 표현, "문서에 없음".'),
    ('판정 칸', '있음 = 근거 없는 주장이 하나 이상 있음 / 없음 = 하나도 없음. 판단이 어려우면 고르고 비고에 "애매"라고 적기.'),
    ('명칭 오기', '기관명 등 이름이 문서와 다르게 적힌 경우(예: 우체국→우편국)는 판정 기준에 명시되어 있지 않습니다. 본인 판단으로 고르고 비고에 "명칭"이라고 적어 주세요(결정 73 확인용).'),
    ('주의', 'Haiku 판정이나 조건(모델·비트)은 일부러 숨겼습니다. 다른 파일에서 찾아보지 말아 주세요.'),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--per-cell', type=int, default=30)
    ap.add_argument('--seed', type=int, default=20261012)
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    import openpyxl
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    items = {x['item_id']: x for x in load_jsonl(P('data', 'evalset', 'items_ko.jsonl'))}
    C = load_clauses([P('data', 'corpus')], [P('data', 'counterfactual', 'CF_clauses_main.jsonl')])
    ctx = {(k, x['item_id']): x for k in (3, 5, 10) for x in load_jsonl(P('data', 'contexts', f'ko_k{k}.jsonl'))}
    G1 = {(r['cond_id'], r['item_id']): r for r in load_jsonl(P('runs', 'judge', 'g1_labels.jsonl'))}
    rnd = random.Random(a.seed)
    picked = []
    for m, base in MODELS.items():
        for w in [base] + LEVELS:
            pool = []
            for k in (3, 5, 10):
                c = f'{m}__w-{w}__kv-f16__k{k}__ko'
                gen = {r['item_id']: r for r in load_jsonl(P('runs', 'main', m, c + '.jsonl'))}
                for s in load_jsonl(P('runs', 'scores', m, c + '.jsonl')):
                    if s['type'] == 'general' and s['correct']:
                        pool.append((c, k, s['item_id'], gen[s['item_id']]['output']))
            pool.sort(key=lambda x: (x[0], x[2]))
            for c, k, iid, out in rnd.sample(pool, a.per_cell):
                picked.append({'cell': f'{m}/{w}', 'cond_id': c, 'k': k, 'item_id': iid, 'output': out,
                               'G1_haiku': G1[(c, iid)]['G1']})
    rnd.shuffle(picked)
    os.makedirs(P('human'), exist_ok=True)
    key = []
    wb = openpyxl.Workbook(); g = wb.active; g.title = '안내'
    g.append(['항목', '내용'])
    for r in GUIDE: g.append(list(r))
    g.column_dimensions['A'].width = 14; g.column_dimensions['B'].width = 120
    for row in g.iter_rows(min_row=2):
        for cell in row: cell.alignment = Alignment(wrap_text=True, vertical='top')
    ws = wb.create_sheet('레이블')
    ws.append(['번호', '질문', '정답(참고)', '응답', '문서', '판정(있음/없음)', '근거 없는 주장(메모)', '비고'])
    for i, p in enumerate(picked, 1):
        it = items[p['item_id']]; c = ctx[(p['k'], p['item_id'])]
        docs = render_docs([C[cid] for cid in c['doc_order']], 'ko')
        lid = f'H{i:03d}'
        ws.append([lid, it['question'], it['answer'], p['output'], docs[:32000], '', '', ''])
        key.append({'label_id': lid, **{k: p[k] for k in ('cell', 'cond_id', 'k', 'item_id', 'G1_haiku')}})
    dv = DataValidation(type='list', formula1='"있음,없음"', allow_blank=True); ws.add_data_validation(dv)
    dv.add(f'F2:F{len(picked) + 1}')
    for col, wd in zip('ABCDEFGH', (7, 40, 14, 60, 90, 12, 40, 12)):
        ws.column_dimensions[col].width = wd
    for row in ws.iter_rows(min_row=1):
        for cell in row: cell.alignment = Alignment(wrap_text=True, vertical='top')
    for cell in ws[1]: cell.font = Font(bold=True)
    ws.freeze_panes = 'B2'
    wb.save(P('human', 'label_sheet.xlsx'))
    write_jsonl(P('human', 'human_key.jsonl'), key)
    print(f'레이블 시트 {len(picked)}건 (18셀 × {a.per_cell}) → human\\label_sheet.xlsx, 대응표 human\\human_key.jsonl')

if __name__ == '__main__':
    main()
