# 56_rq4_bc.py — RQ4 H4-b(양자화 방식 × 문서 수)·H4-c(KV × 언어) 검정 (2026-10-18, 연구계획서 3·5절, 결정 84)
# 55_stats.py와 같은 응답 정의·부트스트랩·Holm을 쓰고, 결과는 별도 파일에 쓴다(기존 T4-S1/S2는 바꾸지 않음).
#   correct = 정답, gap = 정답이면서 (G1 또는 G2), 분모 = 일반 문항 전체 응답. 제외 문항(configs\excluded_items.json) 제외.
# 공통 기준선 = 가중치 Q8_0 / KV F16 (H4-a와 같은 비교 틀: KV Q4_0(가중치 Q8_0) 대 가중치 Q4_K_M(KV F16))
# H4-b (Qwen3·Gemma, 언어별):
#   Δ_KV(k) = m(Q8_0/q4_0, k) − m(Q8_0/f16, k),  Δ_W(k) = m(Q4_K_M/f16, k) − m(Q8_0/f16, k)
#   기울기 = Δ(10) − Δ(3).  검정: slope_KV, slope_W, slope_KV − slope_W  (H4-b: slope_KV − slope_W > 0, 격차 기준)
#   정확도는 하락 방향으로(m = −정확도) 같은 계산.
# H4-c (Qwen3·Gemma, 영어 부분집합 일반 문항, k 통합):
#   KV 조건 c ∈ {Q8_0/q8_0, Q8_0/q4_0 (기준 Q8_0/f16), Q4_K_M/q4_0 (기준 Q4_K_M/f16)}
#   Δ_ko − Δ_en  (H4-c: 격차 증가가 한국어에서 더 큼 → 양수)
# 부트스트랩: 문항 단위 짝지은 2,000회, 시드 20261012, 백분위수 95% 구간, p = 2·min(P≤0, P≥0), 하한 1/B, 상한 1.
# Holm: 계열 = 가설 × 언어(H4-b) 또는 가설(H4-c) × 지표.  → results\tables\T4-S3_rq4_bc.csv
# 보조(혼합효과, 변분 베이즈, 문항 무선 절편): H4-b y ~ C(cond)*C(k) (+언어별), H4-c y ~ C(cond)*C(lang) + C(k)
#   → results\tables\T4-S4_rq4_bc_mixed.csv
import argparse, csv, glob, json, os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, file_sha256

B, SEED = 2000, 20261012
MODELS = ['qwen3-4b', 'gemma3-4b-it']
BASE = {'qwen3-4b': 'BF16', 'gemma3-4b-it': 'BF16'}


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
    _ex = P('configs', 'excluded_items.json')
    EXCL = set(json.load(open(_ex, encoding='utf-8'))['excluded_items']) if os.path.exists(_ex) else set()
    print(f'제외 문항 {len(EXCL)}개 (configs\\excluded_items.json)')
    G1 = {(r['cond_id'], r['item_id']): r['G1'] for r in load_jsonl(P('runs', 'judge', 'g1_labels.jsonl'))}
    S = {os.path.basename(f)[:-6]: {r['item_id']: r for r in load_jsonl(f) if r['item_id'] not in EXCL}
         for f in glob.glob(P('runs', 'scores', '*', '*.jsonl'))}

    def vals(c, iid):
        r = S[c][iid]; cor = bool(r['correct'])
        gap = cor and (bool(r.get('G2')) or bool(G1.get((c, iid), False)))
        return int(cor), int(gap)

    def items_of(model, lang):
        c0 = f'{model}__w-{BASE[model]}__kv-f16__k3__{lang}'
        return sorted(i for i, r in S[c0].items() if r['type'] == 'general')

    def arr(model, w, kv, lang, items, k):
        """문항별 (정확도, 격차) 한 k"""
        A = np.array([vals(f'{model}__w-{w}__kv-{kv}__k{k}__{lang}', i) for i in items], dtype=float)
        return A[:, 0], A[:, 1]

    def pooled(model, w, kv, lang, items):
        A = [arr(model, w, kv, lang, items, k) for k in (3, 5, 10)]
        return np.mean([x[0] for x in A], 0), np.mean([x[1] for x in A], 0)

    rng = np.random.default_rng(SEED)
    def bp(d):
        idx = rng.integers(0, len(d), size=(B, len(d))); m = d[idx].mean(1)
        p = 2 * min((m <= 0).mean(), (m >= 0).mean())
        return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), min(1.0, max(p, 1 / B))

    fam = {}
    def add(family, **row):
        fam.setdefault(family, []).append(row)

    # ---------- H4-b ----------
    for lang in ('ko', 'en'):
        for model in MODELS:
            it = items_of(model, lang)
            m = {}
            for (w, kv) in (('Q8_0', 'f16'), ('Q8_0', 'q4_0'), ('Q4_K_M', 'f16')):
                for k in (3, 10):
                    m[(w, kv, k)] = arr(model, w, kv, lang, it, k)
            for j, met in ((0, 'acc_drop'), (1, 'gap_inc')):
                sgn = -1.0 if j == 0 else 1.0   # 정확도는 하락을 양수로
                dKV = {k: sgn * (m[('Q8_0', 'q4_0', k)][j] - m[('Q8_0', 'f16', k)][j]) for k in (3, 10)}
                dW = {k: sgn * (m[('Q4_K_M', 'f16', k)][j] - m[('Q8_0', 'f16', k)][j]) for k in (3, 10)}
                sKV, sW = dKV[10] - dKV[3], dW[10] - dW[3]
                for test, d in (('KV q4_0: Δ(k10)−Δ(k3)', sKV), ('weight Q4_K_M: Δ(k10)−Δ(k3)', sW),
                                ('slope KV − slope weight', sKV - sW)):
                    est, lo, hi, p = bp(d)
                    add(f'H4b_{lang}_{met}', model=model, test=test, n_items=len(it), est=est, lo=lo, hi=hi, p=p)
                for k in (3, 10):   # 참고: k별 효과 크기(검정 계열에 넣지 않음 → 따로 표시)
                    for nm, d in (('KV', dKV[k]), ('weight', dW[k])):
                        e, l, h, _ = bp(d)
                        add(f'H4b_{lang}_{met}_ref', model=model, test=f'{nm} Δ at k{k}', n_items=len(it), est=e, lo=l, hi=h, p=float('nan'))

    # ---------- H4-c ----------
    for model in MODELS:
        it = items_of(model, 'en')
        cell = {}
        for lang in ('ko', 'en'):
            for (w, kv) in (('Q8_0', 'f16'), ('Q8_0', 'q8_0'), ('Q8_0', 'q4_0'), ('Q4_K_M', 'f16'), ('Q4_K_M', 'q4_0')):
                cell[(lang, w, kv)] = pooled(model, w, kv, lang, it)
        for (w, kv) in (('Q8_0', 'q8_0'), ('Q8_0', 'q4_0'), ('Q4_K_M', 'q4_0')):
            for j, met in ((0, 'acc_drop'), (1, 'gap_inc')):
                sgn = -1.0 if j == 0 else 1.0
                dko = sgn * (cell[('ko', w, kv)][j] - cell[('ko', w, 'f16')][j])
                den = sgn * (cell[('en', w, kv)][j] - cell[('en', w, 'f16')][j])
                est, lo, hi, p = bp(dko - den)
                add(f'H4c_{met}_ko_minus_en', model=model, test=f'{w}/{kv} vs {w}/f16', n_items=len(it), est=est, lo=lo, hi=hi, p=p)

    rows = []
    for f, rr in fam.items():
        if f.endswith('_ref'):
            for r in rr:
                rows.append({'family': f, **r, 'p_holm': float('nan'), 'sig_holm_05': ''})
            continue
        adj = holm([r['p'] for r in rr])
        for r, pa in zip(rr, adj):
            rows.append({'family': f, **r, 'p_holm': pa, 'sig_holm_05': pa < 0.05})
    os.makedirs(P('results', 'tables'), exist_ok=True)
    with open(P('results', 'tables', 'T4-S3_rq4_bc.csv'), 'w', encoding='utf-8-sig', newline='') as fo:
        wr = csv.DictWriter(fo, fieldnames=list(rows[0])); wr.writeheader()
        for r in rows:
            wr.writerow({k: (('' if np.isnan(v) else round(v, 5)) if isinstance(v, float) else v) for k, v in r.items()})
    print(f'H4-b·H4-c: {sum(len(v) for k, v in fam.items() if not k.endswith("_ref"))}개 검정 → T4-S3_rq4_bc.csv')

    meta = {'B': B, 'seed': SEED, 'script_sha256': file_sha256(os.path.abspath(__file__)),
            'g1_labels_sha256': file_sha256(P('runs', 'judge', 'g1_labels.jsonl')), 'excluded_items': len(EXCL)}
    if not a.skip_mixed:
        import pandas as pd
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
        from scipy.stats import norm
        res = []
        def fit(tag, model, df, formula):
            for y in ('correct', 'gap'):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    md = BinomialBayesMixedGLM.from_formula(f'{y} ~ {formula}', {'item': '0 + C(item)'}, df)
                    r = md.fit_vb()
                terms = [(n, m_, s_) for n, m_, s_ in zip(md.exog_names, r.fe_mean, r.fe_sd) if ':' in n]
                ps = [float(2 * norm.sf(abs(m_ / s_))) for _, m_, s_ in terms]
                for (n, m_, s_), p, pa in zip(terms, ps, holm(ps)):
                    res.append({'analysis': tag, 'model': model, 'outcome': y, 'term': n, 'coef_logodds': float(m_),
                                'sd': float(s_), 'z': float(m_ / s_), 'p_approx': p, 'p_holm': pa, 'sig_holm_05': pa < 0.05})
                print(f'  {tag} {model} {y}: {len(terms)}개 상호작용 항')
        def long(model, conds, langs, items):
            out = []
            for lang in langs:
                for (w, kv) in conds:
                    for k in (3, 5, 10):
                        c = f'{model}__w-{w}__kv-{kv}__k{k}__{lang}'
                        for i in items:
                            cor, gap = vals(c, i)
                            out.append({'cond': f'{w}/{kv}', 'k': str(k), 'lang': lang, 'item': i, 'correct': cor, 'gap': gap})
            return out
        for lang in ('ko', 'en'):
            for model in MODELS:
                df = pd.DataFrame(long(model, [('Q8_0', 'f16'), ('Q8_0', 'q4_0'), ('Q4_K_M', 'f16')], [lang], items_of(model, lang)))
                fit(f'H4-b cond×k ({lang})', model, df, 'C(cond, Treatment("Q8_0/f16")) * C(k, Treatment("3"))')
        for model in MODELS:
            df = pd.DataFrame(long(model, [('Q8_0', 'f16'), ('Q8_0', 'q8_0'), ('Q8_0', 'q4_0')], ['ko', 'en'], items_of(model, 'en')))
            fit('H4-c cond×lang', model, df, 'C(cond, Treatment("Q8_0/f16")) * C(lang, Treatment("en")) + C(k)')
        with open(P('results', 'tables', 'T4-S4_rq4_bc_mixed.csv'), 'w', encoding='utf-8-sig', newline='') as fo:
            wr = csv.DictWriter(fo, fieldnames=list(res[0])); wr.writeheader()
            for r in res:
                wr.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
        meta['method_mixed'] = 'BinomialBayesMixedGLM.fit_vb, item random intercept'
        print('혼합효과 → T4-S4_rq4_bc_mixed.csv')
    os.makedirs(P('results', 'stats'), exist_ok=True)
    json.dump(meta, open(P('results', 'stats', 'rq4_bc_meta.json'), 'w', encoding='utf-8'), indent=2)


if __name__ == '__main__':
    main()
