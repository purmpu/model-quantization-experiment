# 63_blind_kappa.py — G1 블라인드 재판정과 Haiku 판정의 일치도 (2026-11-30, 결정 92 — 사람 판정을 보기 전에 고정)
# 입력: human\blind2_labels.json (시트에서 내보낸 결과), human\blind2_key.jsonl, runs\judge\g1_labels.jsonl,
#       human\human_labels.jsonl (2차 재검토에서 Haiku의 주장·이유를 이미 본 23건 표시용)
# 규칙 (결과를 보기 전 고정):
#   - 사람 "있음" = G1 양성. "판정 불가"와 미판정은 분석에서 빼고 수를 보고한다.
#   - 주 지표: Cohen's κ(Haiku G1 대 사람), Haiku의 정밀도·재현율(사람 판정을 기준), 일치율
#   - 95% 신뢰구간: 응답 단위 부트스트랩 2,000회, 시드 20261012, 백분위수. κ가 정의되지 않는 표본은 빼고 계산
#   - 기억 효과: 2차 재검토에서 주장·이유를 본 23건은 모두 Haiku 양성이다. 그래서 그 응답을 빼면 Haiku 양성이 남지 않아
#     κ·정밀도를 다시 계산할 수 없다. 대신 (a) Haiku 음성 응답(모두 처음 보는 응답)만으로 누락률(사람 양성 비율 = FN/(FN+TN))을
#     보고하고, 정밀도는 기억 효과가 섞일 수 있다고 명시한다
#            (b) 사람이 [명칭]에 체크한 "있음"을 "없음"으로 바꾼 값 (기관명 오기를 G1에서 뺄 때)
#   - 모델별 값을 함께 보고. 셀(모델 × 수준 18개)은 양성이 적어 κ 대신 건수만 부록에 보고
# 출력: results\tables\T3-6_human_blind.csv, results\tables\T3-6b_human_blind_cells.csv, results\stats\human_blind_meta.json
import argparse, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, file_sha256

B, SEED = 2000, 20261012

def stats(h, m):
    h = np.asarray(h, bool); m = np.asarray(m, bool); n = len(h)
    if n == 0:
        return dict(n=0)
    tp = int((h & m).sum()); fp = int((~h & m).sum()); fn = int((h & ~m).sum()); tn = int((~h & ~m).sum())
    po = (tp + tn) / n; pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    kappa = (po - pe) / (1 - pe) if pe < 1 else float('nan')
    prec = tp / (tp + fp) if tp + fp else float('nan'); rec = tp / (tp + fn) if tp + fn else float('nan')
    fomr = fn / (fn + tn) if fn + tn else float('nan')
    return dict(n=n, human_pos=tp + fn, haiku_pos=tp + fp, tp=tp, fp=fp, fn=fn, tn=tn, agree=po, kappa=kappa, precision=prec, recall=rec, miss_rate=fomr)

def boot(h, m, rng):
    h = np.asarray(h, bool); m = np.asarray(m, bool); n = len(h); out = {'kappa': [], 'precision': [], 'recall': [], 'miss_rate': []}
    for _ in range(B):
        idx = rng.integers(0, n, n); s = stats(h[idx], m[idx])
        for k in out:
            if not np.isnan(s[k]): out[k].append(s[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 50 else (None, None) for k, v in out.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    lab = {l['id']: l for l in json.load(open(P('human', 'blind2_labels.json'), encoding='utf-8'))['labels']}
    key = load_jsonl(P('human', 'blind2_key.jsonl'))
    G1 = {(r['cond_id'], r['item_id']): bool(r['G1']) for r in load_jsonl(P('runs', 'judge', 'g1_labels.jsonl'))}
    seen = {r['label_id'] for r in load_jsonl(P('human', 'human_labels.jsonl')) if 'human_pass2' in r}
    rows, n_undec, n_blank = [], 0, 0
    for k in key:
        l = lab.get(k['blind_id'], {}); v = l.get('v', '')
        if not v:
            n_blank += 1; continue
        if v == '판정 불가':
            n_undec += 1; continue
        rows.append({'model': k['cond_id'].split('__')[0], 'cell': k['cond_id'].split('__')[0] + '/' + k['cond_id'].split('__')[1][2:],
                     'human': v == '있음', 'name': bool(l.get('name')), 'amb': bool(l.get('amb')),
                     'haiku': G1[(k['cond_id'], k['item_id'])], 'seen': k['label_id_pass1'] in seen})
    print(f'시트 {len(key)}건: 판정 {len(rows)}, 판정 불가 {n_undec}, 미판정 {n_blank}')
    if n_blank:
        print('⚠ 미판정이 남아 있습니다. 다 채운 뒤 다시 실행하세요.')
    rng = np.random.default_rng(SEED); res = []
    def add(scope, sub, hfun=lambda r: r['human']):
        h = [hfun(r) for r in sub]; m = [r['haiku'] for r in sub]
        s = stats(h, m); ci = boot(h, m, rng) if s['n'] else {}
        res.append({'scope': scope, **s, **{f'{k}_lo': v[0] for k, v in ci.items()}, **{f'{k}_hi': v[1] for k, v in ci.items()}})
    add('all', rows)
    add('name_as_no', rows, lambda r: r['human'] and not r['name'])
    for m in ('qwen3-4b', 'exaone3.5-2.4b', 'gemma3-4b-it'):
        add(f'model:{m}', [r for r in rows if r['model'] == m])
    os.makedirs(P('results', 'tables'), exist_ok=True); os.makedirs(P('results', 'stats'), exist_ok=True)
    keys = ['scope', 'n', 'human_pos', 'haiku_pos', 'tp', 'fp', 'fn', 'tn', 'agree', 'kappa', 'kappa_lo', 'kappa_hi',
            'precision', 'precision_lo', 'precision_hi', 'recall', 'recall_lo', 'recall_hi', 'miss_rate', 'miss_rate_lo', 'miss_rate_hi']
    with open(P('results', 'tables', 'T3-6_human_blind.csv'), 'w', encoding='utf-8-sig', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=keys, extrasaction='ignore'); w.writeheader()
        for r in res: w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    cells = sorted({r['cell'] for r in rows})
    with open(P('results', 'tables', 'T3-6b_human_blind_cells.csv'), 'w', encoding='utf-8-sig', newline='') as fo:
        w = csv.writer(fo); w.writerow(['cell', 'n', 'human_pos', 'haiku_pos', 'both_pos'])
        for c in cells:
            sub = [r for r in rows if r['cell'] == c]
            w.writerow([c, len(sub), sum(r['human'] for r in sub), sum(r['haiku'] for r in sub), sum(r['human'] and r['haiku'] for r in sub)])
    json.dump({'B': B, 'seed': SEED, 'n_sheet': len(key), 'n_decided': len(rows), 'n_undecidable': n_undec, 'n_blank': n_blank,
               'n_seen_before_in_sheet': sum(r['seen'] for r in rows), 'seen_before_all_haiku_pos': all(r['haiku'] for r in rows if r['seen']), 'n_name_flag': sum(r['name'] for r in rows),
               'n_ambiguous': sum(r['amb'] for r in rows),
               'labels_sha256': file_sha256(P('human', 'blind2_labels.json')), 'script_sha256': file_sha256(os.path.abspath(__file__))},
              open(P('results', 'stats', 'human_blind_meta.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    for r in res:
        print(f"{r['scope']:24s} n={r['n']} 사람+{r.get('human_pos')} Haiku+{r.get('haiku_pos')} κ={r.get('kappa', float('nan')):.3f} "
              f"정밀도={r.get('precision', float('nan')):.3f} 재현율={r.get('recall', float('nan')):.3f} 누락률={r.get('miss_rate', float('nan')):.3f}")
    print('→ T3-6_human_blind.csv, T3-6b_human_blind_cells.csv')

if __name__ == '__main__':
    main()
