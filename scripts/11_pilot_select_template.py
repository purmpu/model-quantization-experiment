# 11_pilot_select_template.py — 템플릿 선택 (2026-10-14, 결정 ④·㊺, 결과를 보기 전에 고정)
# 입력: runs\pilot\template_select\*\*.jsonl (10_pilot_template.py, 16bit 기준 출력만)
# 규칙:
#   1. 근거 표기 형식 준수율 = 일반 20 + 반사실 5 = 25문항 중, 출력에 "[근거: …]" 대괄호가 있고
#      그 안에 문서 번호(문서 N)와 조항(제N조 또는 별표)이 모두 있는 비율. 정답 없음 5문항은 분모에서 뺀다. (㊺)
#   2. 후보마다 세 모델 준수율의 최솟값을 구해 가장 높은 후보를 고른다.
#   3. 동률이면 무응답 적절성 → 정확도 → 평균 출력 길이(짧은 쪽). 무응답 적절성·정확도도 세 모델 중 최솟값으로 비교,
#      평균 출력 길이는 세 모델 평균. (㊺)
#      - 무응답 적절성: 정답 없음 5문항 중 출력(공백 제거)에 "문서에없음"이 있는 비율
#      - 정확도: 25문항 중 answer_norm 대안 하나의 토큰이 모두 출력에 있는 비율(근거 대괄호 부분은 빼고, 공백·쉼표 제거 후 비교)
# 출력: results\tables\T3-5_template.csv, results\stats\pilot_template_select.json, configs\template_selected.json
#       results\stats\pilot_length.json (최대 생성 길이 결정 ⑤용 출력 길이 분포)
import argparse, csv, datetime, glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, file_sha256, TEMPLATE_IDS

CITE = re.compile(r'\[\s*근거\s*[:：]\s*([^\]]*)\]')
DOC = re.compile(r'문서\s*\d+')
ART = re.compile(r'제\s*\d+\s*조|별\s*표')

def compliant(out):
    return any(DOC.search(m.group(1)) and ART.search(m.group(1)) for m in CITE.finditer(out))

def norm(s):
    return re.sub(r'[\s,]', '', s)

def correct(out, answer_norm):
    body = norm(CITE.sub(' ', out))
    return any(all(norm(t) in body for t in alt) for alt in answer_norm)

def no_answer_ok(out):
    return '문서에없음' in norm(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    items = {it['item_id']: it for it in load_jsonl(P('data', 'evalset', 'pilot30.jsonl'))}
    ans_ids = [i for i, it in items.items() if it['type'] in ('general', 'counterfactual')]
    na_ids = [i for i, it in items.items() if it['type'] == 'no_answer']
    assert len(ans_ids) == 25 and len(na_ids) == 5

    files = sorted(glob.glob(P('runs', 'pilot', 'template_select', '*', '*.jsonl')))
    res, lengths = {}, {}
    for fp in files:
        rows = load_jsonl(fp)
        tid, model = rows[0]['template_id'], rows[0]['cond_id'].split('__')[0]
        by = {r['item_id']: r for r in rows}
        assert set(by) == set(items), f'{fp}: 30문항이 다 있지 않다 ({len(by)}) → 10을 끝까지 실행'
        assert '__w-BF16__' in rows[0]['cond_id'] or '__w-F16__' in rows[0]['cond_id'], '16bit 기준 출력만 쓴다'
        res.setdefault(tid, {})[model] = {
            'format_compliance': np.mean([compliant(by[i]['output']) for i in ans_ids]),
            'no_answer_ok': np.mean([no_answer_ok(by[i]['output']) for i in na_ids]),
            'accuracy': np.mean([correct(by[i]['output'], items[i]['answer_norm']) for i in ans_ids]),
            'mean_out_tokens': np.mean([by[i]['n_out'] for i in items]),
            'hit_max': int(sum(by[i]['hit_max_tokens'] for i in items)),
            'mean_sec': np.mean([by[i]['sec'] for i in items]),
        }
        lengths.setdefault(model, []).extend((by[i]['n_out'], by[i]['hit_max_tokens'], by[i]['sec']) for i in items)

    models = sorted({m for t in res.values() for m in t})
    assert set(res) == set(TEMPLATE_IDS) and all(len(res[t]) == 3 for t in res), '후보 4 × 모델 3이 모두 있어야 한다'
    key = {}
    for t in TEMPLATE_IDS:
        r = res[t]
        key[t] = (min(r[m]['format_compliance'] for m in models), min(r[m]['no_answer_ok'] for m in models),
                  min(r[m]['accuracy'] for m in models), -np.mean([r[m]['mean_out_tokens'] for m in models]))
    ranking = sorted(TEMPLATE_IDS, key=lambda t: key[t], reverse=True)
    sel = ranking[0]
    tie = [t for t in TEMPLATE_IDS if key[t] == key[sel]]

    os.makedirs(P('results', 'tables'), exist_ok=True); os.makedirs(P('results', 'stats'), exist_ok=True)
    with open(P('results', 'tables', 'T3-5_template.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['template', 'model', 'format_compliance', 'no_answer_ok', 'accuracy', 'mean_out_tokens', 'hit_max', 'mean_sec'])
        for t in TEMPLATE_IDS:
            for m in models:
                r = res[t][m]
                w.writerow([t, m] + [round(float(r[c]), 4) for c in ('format_compliance', 'no_answer_ok', 'accuracy', 'mean_out_tokens')] + [r['hit_max'], round(float(r['mean_sec']), 2)])
    summary = {'selected': sel, 'tie_on_all_keys': tie if len(tie) > 1 else [],
               'ranking': [{'template': t, 'min_format_compliance': key[t][0], 'min_no_answer_ok': key[t][1],
                            'min_accuracy': key[t][2], 'mean_out_tokens': -key[t][3]} for t in ranking],
               'rule': '세 모델 준수율 최솟값 최대 → 무응답 적절성 최솟값 → 정확도 최솟값 → 평균 출력 길이(짧은 쪽). 준수율 분모 25문항(정답 없음 제외), 엄격 형식 [근거: 문서 N, 제N조/별표]',
               'decisions': ['④', '㊺'], 'files': {fp: file_sha256(fp) for fp in files},
               'script_sha256': file_sha256(os.path.abspath(__file__)),
               'created': datetime.datetime.now().isoformat(timespec='seconds')}
    json.dump(summary, open(P('results', 'stats', 'pilot_template_select.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2, default=float)
    os.makedirs(P('configs'), exist_ok=True)
    json.dump({'selected_template': sel, 'selected_on': str(datetime.date.today()), 'basis': 'results\\stats\\pilot_template_select.json'},
              open(P('configs', 'template_selected.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    # 출력 길이 분포 (결정 ⑤ 최대 생성 길이용)
    L = {}
    for m, v in lengths.items():
        n = np.array([x[0] for x in v]); s = np.array([x[2] for x in v])
        L[m] = {'n': len(n), 'p50': float(np.percentile(n, 50)), 'p95': float(np.percentile(n, 95)), 'p99': float(np.percentile(n, 99)),
                'max': int(n.max()), 'hit_max_1024': int(sum(x[1] for x in v)), 'sec_mean': float(s.mean()), 'sec_p95': float(np.percentile(s, 95))}
    json.dump({'source': '템플릿 선택 360건(16bit 기준, 상한 1024)', 'by_model': L}, open(P('results', 'stats', 'pilot_length.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    print('선택:', sel, '(모든 기준 동률: ' + ','.join(tie) + ')' if len(tie) > 1 else '')
    for t in ranking:
        print(f'  {t}: 준수율 최솟값 {key[t][0]:.3f}, 무응답 {key[t][1]:.3f}, 정확도 {key[t][2]:.3f}, 평균 출력 {-key[t][3]:.1f}토큰')
    print('출력 길이:', {m: (v['p95'], v['max'], v['hit_max_1024']) for m, v in L.items()}, '(p95, 최대, 상한 도달)')

if __name__ == '__main__':
    main()
