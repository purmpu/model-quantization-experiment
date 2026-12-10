# 55_stats.py — 통계 검정: Holm 보정·혼합효과 로지스틱 회귀·2×2 상호작용 (2026-10-17, 연구계획서 5절, 결정 75)
# 입력: runs\scores, runs\judge\g1_labels.jsonl (50_analyze.py와 같은 응답 정의)
#   correct = 정답, gap = 정답이면서 (G1 또는 G2) — 일반 문항 전체 응답이 분모(결정 63-④)
# A. Holm 보정 (부트스트랩 p): 문항 단위 짝지은 부트스트랩 2,000회(시드 20261012)의 양측 p = 2·min(P(d≤0), P(d≥0)),
#    하한 1/B. 계열 = 표 하나 × 지표 하나(예: 한국어 RQ1 Δ격차 15개) 안에서 Holm.
#    → results\tables\T4-S1_holm.csv
# B. 혼합효과 로지스틱 회귀 (statsmodels BinomialBayesMixedGLM, 변분 베이즈, 문항 무선 절편), 모델마다 따로:
#    RQ2  y ~ C(level)*C(lang) + C(k)      (영어 부분집합 일반 120문항, 두 언어)
#    RQ3  y ~ C(level)*C(k)                 (한국어 일반 400문항)
#    RQ4  y ~ C(weight)*C(kv) + C(k)        (Qwen3·Gemma, 가중치 Q8_0/Q4_K_M × KV f16/q4_0, 언어별)
#    상호작용 항의 사후 평균·표준편차·z·p(정규 근사)와 모델×결과 안 Holm → results\tables\T4-S2_mixed.csv
#    (변분 베이즈 근사라 p는 근사값임을 3.8절에 명시)
# C. 2×2 상호작용 차이 (부트스트랩): (Q4_K_M/q4_0 − Q4_K_M/f16) − (Q8_0/q4_0 − Q8_0/f16) → T4-S1에 포함
import argparse, csv, glob, json, os, re, sys, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, file_sha256

LEVELS = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M']
BASE = {'qwen3-4b': 'BF16', 'gemma3-4b-it': 'BF16', 'exaone3.5-2.4b': 'F16'}
MODELS = ['qwen3-4b', 'exaone3.5-2.4b', 'gemma3-4b-it']
B, SEED = 2000, 20261012

def holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); adj = [0.0] * m; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--skip-mixed', action='store_true')
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    # 사후 검수 삭제 문항(결정 74·80): 모든 RQ 분석에서 제외, 대체 없음
    _ex = P('configs', 'excluded_items.json')
    EXCL = set(json.load(open(_ex, encoding='utf-8'))['excluded_items']) if os.path.exists(_ex) else set()
    print(f'제외 문항 {len(EXCL)}개 (configs\\excluded_items.json)')
    G1 = {(r['cond_id'], r['item_id']): r['G1'] for r in load_jsonl(P('runs', 'judge', 'g1_labels.jsonl'))}
    S = {os.path.basename(f)[:-6]: {r['item_id']: r for r in load_jsonl(f) if r['item_id'] not in EXCL} for f in glob.glob(P('runs', 'scores', '*', '*.jsonl'))}

    def vals(c, iid):
        r = S[c][iid]; cor = bool(r['correct'])
        gap = cor and (bool(r.get('G2')) or bool(G1.get((c, iid), False)))
        return int(cor), int(gap)

    def items_of(model, lang):
        c0 = f'{model}__w-{BASE[model]}__kv-f16__k3__{lang}'
        return sorted(i for i, r in S[c0].items() if r['type'] == 'general')

    def per_item(model, w, kv, lang, items, ks=(3, 5, 10)):
        A = np.array([[vals(f'{model}__w-{w}__kv-{kv}__k{k}__{lang}', i) for k in ks] for i in items], dtype=float)
        return A[:, :, 0].mean(1), A[:, :, 1].mean(1)   # 문항별 정확도, 격차 (k 평균)

    rng = np.random.default_rng(SEED)
    def bp(d):
        idx = rng.integers(0, len(d), size=(B, len(d))); m = d[idx].mean(1)
        p = 2 * min((m <= 0).mean(), (m >= 0).mean())
        return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), min(1.0, max(p, 1 / B))

    fam = {}   # family -> list of rows
    def add(family, **row):
        fam.setdefault(family, []).append(row)
    # RQ1
    for lang in ('ko', 'en'):
        for model in MODELS:
            it = items_of(model, lang); a0, g0 = per_item(model, BASE[model], 'f16', lang, it)
            for lv in LEVELS:
                a1, g1 = per_item(model, lv, 'f16', lang, it)
                for met, d in (('acc_drop', a0 - a1), ('gap_inc', g1 - g0)):
                    est, lo, hi, p = bp(d); add(f'RQ1_{lang}_{met}', model=model, test=lv, est=est, lo=lo, hi=hi, p=p)
    # RQ2
    for model in MODELS:
        it = items_of(model, 'en')
        k0a, k0g = per_item(model, BASE[model], 'f16', 'ko', it); e0a, e0g = per_item(model, BASE[model], 'f16', 'en', it)
        for lv in LEVELS:
            ka, kg = per_item(model, lv, 'f16', 'ko', it); ea, eg = per_item(model, lv, 'f16', 'en', it)
            for met, d in (('gap_inc_ko_minus_en', (kg - k0g) - (eg - e0g)), ('acc_drop_ko_minus_en', (k0a - ka) - (e0a - ea))):
                est, lo, hi, p = bp(d); add(f'RQ2_{met}', model=model, test=lv, est=est, lo=lo, hi=hi, p=p)
    # RQ4: KV vs 같은 가중치 F16, 2×2 상호작용
    for lang in ('ko', 'en'):
        for model in ('qwen3-4b', 'gemma3-4b-it'):
            it = items_of(model, lang)
            cell = {(w, kv): per_item(model, w, kv, lang, it) for w in ('Q8_0', 'Q4_K_M') for kv in ('f16', 'q4_0')}
            cell[('Q8_0', 'q8_0')] = per_item(model, 'Q8_0', 'q8_0', lang, it)
            for (w, kv) in (('Q8_0', 'q8_0'), ('Q8_0', 'q4_0'), ('Q4_K_M', 'q4_0')):
                for j, met in ((0, 'acc_drop'), (1, 'gap_inc')):
                    d = (cell[(w, 'f16')][j] - cell[(w, kv)][j]) if j == 0 else (cell[(w, kv)][j] - cell[(w, 'f16')][j])
                    est, lo, hi, p = bp(d); add(f'RQ4_{lang}_{met}', model=model, test=f'{w}/{kv} vs {w}/f16', est=est, lo=lo, hi=hi, p=p)
            for j, met in ((0, 'acc'), (1, 'gap')):
                d = (cell[('Q4_K_M', 'q4_0')][j] - cell[('Q4_K_M', 'f16')][j]) - (cell[('Q8_0', 'q4_0')][j] - cell[('Q8_0', 'f16')][j])
                est, lo, hi, p = bp(d); add(f'RQ4_{lang}_2x2_{met}', model=model, test='(Q4q4−Q4f16)−(Q8q4−Q8f16)', est=est, lo=lo, hi=hi, p=p)
    rows = []
    for f, rr in fam.items():
        adj = holm([r['p'] for r in rr])
        for r, pa in zip(rr, adj):
            rows.append({'family': f, **r, 'p_holm': pa, 'sig_holm_05': pa < 0.05})
    os.makedirs(P('results', 'tables'), exist_ok=True)
    with open(P('results', 'tables', 'T4-S1_holm.csv'), 'w', encoding='utf-8-sig', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader()
        for r in rows: w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    print(f'Holm: {len(rows)}개 검정, {len(fam)}개 계열 → T4-S1_holm.csv')
    if a.skip_mixed:
        return

    # ---------- B. 혼합효과 로지스틱 ----------
    import pandas as pd
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    from scipy.stats import norm
    def long(model, conds, lang, items):
        out = []
        for (w, kv, lvname) in conds:
            for k in (3, 5, 10):
                c = f'{model}__w-{w}__kv-{kv}__k{k}__{lang}'
                for i in items:
                    cor, gap = vals(c, i)
                    out.append({'level': lvname, 'weight': w, 'kv': kv, 'k': str(k), 'lang': lang, 'item': i, 'correct': cor, 'gap': gap})
        return out
    res = []
    def fit(tag, model, df, formula, keep):
        for y in ('correct', 'gap'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                md = BinomialBayesMixedGLM.from_formula(f'{y} ~ {formula}', {'item': '0 + C(item)'}, df)
                r = md.fit_vb()
            names = md.exog_names; mean = r.fe_mean; sd = r.fe_sd
            terms = [(n, m_, s_) for n, m_, s_ in zip(names, mean, sd) if keep(n)]
            ps = [float(2 * norm.sf(abs(m_ / s_))) for _, m_, s_ in terms]
            for (n, m_, s_), p, pa in zip(terms, ps, holm(ps)):
                res.append({'analysis': tag, 'model': model, 'outcome': y, 'term': n, 'coef_logodds': float(m_), 'sd': float(s_),
                            'z': float(m_ / s_), 'p_approx': p, 'p_holm': pa, 'sig_holm_05': pa < 0.05})
            print(f'  {tag} {model} {y}: {len(terms)}개 상호작용 항')
    for model in MODELS:
        conds = [(BASE[model], 'f16', '0_16bit')] + [(lv, 'f16', f'{i + 1}_{lv}') for i, lv in enumerate(LEVELS)]
        it = items_of(model, 'en')
        df = pd.DataFrame(long(model, conds, 'ko', it) + long(model, conds, 'en', it))
        fit('RQ2 level×lang', model, df, 'C(level) * C(lang, Treatment("en")) + C(k)', lambda n: ':' in n)
        df = pd.DataFrame(long(model, conds, 'ko', items_of(model, 'ko')))
        fit('RQ3 level×k', model, df, 'C(level) * C(k)', lambda n: ':' in n)
    for lang in ('ko', 'en'):
        for model in ('qwen3-4b', 'gemma3-4b-it'):
            conds = [(w, kv, f'{w}/{kv}') for w in ('Q8_0', 'Q4_K_M') for kv in ('f16', 'q4_0')]
            df = pd.DataFrame(long(model, conds, lang, items_of(model, lang)))
            fit(f'RQ4 weight×kv ({lang})', model, df, 'C(weight, Treatment("Q8_0")) * C(kv, Treatment("f16")) + C(k)', lambda n: ':' in n)
    with open(P('results', 'tables', 'T4-S2_mixed.csv'), 'w', encoding='utf-8-sig', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=list(res[0])); w.writeheader()
        for r in res: w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    json.dump({'B': B, 'seed': SEED, 'script_sha256': file_sha256(os.path.abspath(__file__)),
               'g1_labels_sha256': file_sha256(P('runs', 'judge', 'g1_labels.jsonl')), 'method_mixed': 'BinomialBayesMixedGLM.fit_vb, item random intercept'},
              open(P('results', 'stats', 'stats_meta.json'), 'w', encoding='utf-8'), indent=2)
    print('혼합효과 → T4-S2_mixed.csv')

if __name__ == '__main__':
    main()
