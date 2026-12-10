# 55b_rq3_covariates.py — RQ3 혼합효과 회귀에 계획서 공변량 추가 (2026-11-30, 결정 91, 연구계획서 5절 RQ3)
# 입력: runs\scores (정답 위치 gold_position, 답 유형 answer_type), runs\main (입력 토큰 수 n_in), runs\judge\g1_labels.jsonl
# 출력: results\tables\T4-S5_rq3_covariates.csv, results\stats\rq3_covariates_meta.json
# 모형 (55_stats.py RQ3와 같은 데이터·같은 추정법, 한국어 일반 문항, 가중치 6수준 × k 3수준, 모델마다 따로):
#   base  y ~ C(level)*C(k)                                         (55_stats.py RQ3 재현 → T4-S2와 대조)
#   cov   y ~ C(level)*C(k) + C(pos) + len_z + C(atype)
#     pos   정답 문서 위치: first(1번째) / middle / last(k번째)  — 중간 위치 손실(lost in the middle)을 U자형으로 허용
#     len_z 입력 토큰 수의 로그를 같은 모델·같은 k 안에서 표준화 (k와의 공선성을 피해 'k가 같을 때 더 긴 입력'의 효과)
#     atype 답 유형: num(숫자) / np(명사구), 기준 num
#   입력 토큰 수는 프롬프트에서 정해지므로 비트 수준과 무관하다(같은 문항·k면 수준 간 n_in 동일, 실행 시 확인).
#   상호작용 항: 모델×결과 안 Holm (55와 같음). 공변량 계수는 Holm 없이 보고.
#   변분 베이즈(BinomialBayesMixedGLM.fit_vb, 문항 무선 절편) — p는 근사값, 방향 확인용(3.8절)
# 결과를 본 뒤 추가한 분석이 아니라 계획서에 있던 공변량을 뒤늦게 넣은 것. 다만 실행은 본 결과(T4-S2)를 본 뒤다.
import argparse, csv, glob, json, os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, file_sha256

LEVELS = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M']
BASE = {'qwen3-4b': 'BF16', 'gemma3-4b-it': 'BF16', 'exaone3.5-2.4b': 'F16'}
MODELS = ['qwen3-4b', 'exaone3.5-2.4b', 'gemma3-4b-it']
KS = (3, 5, 10)

def holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); adj = [0.0] * m; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    import pandas as pd
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    from scipy.stats import norm
    _ex = P('configs', 'excluded_items.json')
    EXCL = set(json.load(open(_ex, encoding='utf-8'))['excluded_items']) if os.path.exists(_ex) else set()
    print(f'제외 문항 {len(EXCL)}개')
    G1 = {(r['cond_id'], r['item_id']): r['G1'] for r in load_jsonl(P('runs', 'judge', 'g1_labels.jsonl'))}

    def scores(c):
        return {r['item_id']: r for r in load_jsonl(P('runs', 'scores', c.split('__')[0], c + '.jsonl')) if r['item_id'] not in EXCL}

    res = []
    for model in MODELS:
        # 입력 토큰 수 (16bit 기준 생성 로그), k마다 로그 표준화
        nin, lz = {}, {}
        for k in KS:
            c = f'{model}__w-{BASE[model]}__kv-f16__k{k}__ko'
            d = {r['item_id']: r['n_in'] for r in load_jsonl(P('runs', 'main', model, c + '.jsonl'))}
            nin[k] = d
        # 비트 수준과 무관한지 확인 (가장 낮은 수준과 비교)
        for k in KS:
            c = f'{model}__w-Q3_K_M__kv-f16__k{k}__ko'
            f = P('runs', 'main', model, c + '.jsonl')
            if os.path.exists(f):
                d = {r['item_id']: r['n_in'] for r in load_jsonl(f)}
                bad = sum(d[i] != nin[k][i] for i in nin[k] if i in d)
                assert bad == 0, f'n_in 불일치 {c} {bad}건'
        rows = []
        for i_lv, w in enumerate([BASE[model]] + LEVELS):
            lvname = '0_16bit' if i_lv == 0 else f'{i_lv}_{w}'
            for k in KS:
                c = f'{model}__w-{w}__kv-f16__k{k}__ko'
                for iid, r in scores(c).items():
                    if r['type'] != 'general':
                        continue
                    cor = bool(r['correct']); gap = cor and (bool(r.get('G2')) or bool(G1.get((c, iid), False)))
                    gp = r['gold_position']
                    pos = 'first' if gp == 1 else 'last' if gp == k else 'middle'
                    rows.append({'level': lvname, 'k': str(k), 'item': iid, 'correct': int(cor), 'gap': int(gap),
                                 'pos': pos, 'atype': r['answer_type'], 'lognin': float(np.log(nin[k][iid]))})
        df = pd.DataFrame(rows)
        df['len_z'] = df.groupby('k')['lognin'].transform(lambda x: (x - x.mean()) / x.std())
        n_items = df['item'].nunique()
        print(f'{model}: 응답 {len(df)}행, 문항 {n_items}, 위치 {df.pos.value_counts().to_dict()}')
        specs = {'base': 'C(level) * C(k)',
                 'cov': 'C(level) * C(k) + C(pos, Treatment("first")) + len_z + C(atype, Treatment("num"))'}
        for spec, formula in specs.items():
            for y in ('correct', 'gap'):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    md = BinomialBayesMixedGLM.from_formula(f'{y} ~ {formula}', {'item': '0 + C(item)'}, df)
                    r = md.fit_vb()
                names = list(md.exog_names); mean = r.fe_mean; sd = r.fe_sd
                inter = [(n, m_, s_) for n, m_, s_ in zip(names, mean, sd) if ':' in n]
                covs = [(n, m_, s_) for n, m_, s_ in zip(names, mean, sd) if ('pos' in n or 'len_z' in n or 'atype' in n)]
                ps = [float(2 * norm.sf(abs(m_ / s_))) for _, m_, s_ in inter]
                for (n, m_, s_), p, pa in zip(inter, ps, holm(ps)):
                    res.append({'spec': spec, 'model': model, 'outcome': y, 'kind': 'interaction', 'term': n, 'coef_logodds': float(m_),
                                'sd': float(s_), 'z': float(m_ / s_), 'p_approx': p, 'p_holm': pa, 'sig_holm_05': pa < 0.05})
                for n, m_, s_ in covs:
                    p = float(2 * norm.sf(abs(m_ / s_)))
                    res.append({'spec': spec, 'model': model, 'outcome': y, 'kind': 'covariate', 'term': n, 'coef_logodds': float(m_),
                                'sd': float(s_), 'z': float(m_ / s_), 'p_approx': p, 'p_holm': None, 'sig_holm_05': None})
                print(f'  {spec} {y}: 상호작용 {len(inter)}개, 공변량 {len(covs)}개')
    os.makedirs(P('results', 'tables'), exist_ok=True); os.makedirs(P('results', 'stats'), exist_ok=True)
    with open(P('results', 'tables', 'T4-S5_rq3_covariates.csv'), 'w', encoding='utf-8-sig', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=list(res[0])); w.writeheader()
        for r in res: w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    json.dump({'script_sha256': file_sha256(os.path.abspath(__file__)),
               'g1_labels_sha256': file_sha256(P('runs', 'judge', 'g1_labels.jsonl')),
               'method_mixed': 'BinomialBayesMixedGLM.fit_vb, item random intercept', 'excluded_items': len(EXCL)},
              open(P('results', 'stats', 'rq3_covariates_meta.json'), 'w', encoding='utf-8'), indent=2)
    print('→ T4-S5_rq3_covariates.csv')

if __name__ == '__main__':
    main()
