# 50_analyze.py — 지표 집계·안전 비트 수(⑲)·RQ1~RQ4 표와 그림 (2026-10-17, 결정 ⑰·⑱·63)
# 입력: runs\scores\*\*.jsonl (30_score_rules.py), runs\judge\g1_labels.jsonl (40_judge_g1.py, 없으면 G1 미판정으로 표시)
# 출력: results\tables\T4-0_conditions.csv   조건별 지표 (모든 조건)
#       results\tables\T4-1_safe_bits_{ko,en}.csv  모델 × 비트 수준 판정표 (4.1·4.2절)
#       results\tables\T4-4_kv.csv          KV 조건 통과·탈락 (4.4절)
#       results\tables\T4-2_lang_interaction.csv  한국어−영어 격차 증가 차이 (같은 120문항, 4.2절)
#       results\tables\T4-3_by_k.csv, T4-3_by_format.csv  문서 수·형식별 변화량 (4.3절)
#       results\figures\F4-1_{ko,en}.png    비트 수준별 정확도·격차 (95% CI)
#       results\stats\analysis_meta.json
# 규칙(63, 결과 계산 전 고정):
#   대상 일반 문항, k=3/5/10 통합, 문항 단위 짝지은 부트스트랩 2,000회·백분위수·양측 95%(상한 97.5%)·시드 20261012
#   격차 = 정답이면서 (G1 또는 G2) 인 응답 / 일반 문항 전체 응답, 16bit 기준 정확도 = 모델별 점추정
#   (가) 주 기준: 정확도 하락 상한 ≤ 0.05×acc16 AND 격차 증가 상한 ≤ 3%p
#   (가) 정확도 단독: 정확도 조건만,  (나) MLPerf식: 점추정 acc ≥ 0.99×acc16 (정확도만)
#   고정순서: Q8_0 → Q6_K → Q5_K_M → Q4_K_M → Q3_K_M, 처음 탈락하면 멈추고 안전 비트 = 바로 윗단계
#   통과 없음 → "16bit만"
#   보조 표기: 회복률, Liu et al. 라벨(하락 ≤1%p 무손실, 1~3%p 보통, >3%p 위험), 정답 중 근거 오류율
import argparse, csv, datetime, glob, json, os, re, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, file_sha256

LEVELS = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M']
BASE = {'qwen3-4b': 'BF16', 'gemma3-4b-it': 'BF16', 'exaone3.5-2.4b': 'F16'}
MODELS = ['qwen3-4b', 'exaone3.5-2.4b', 'gemma3-4b-it']
KS = (3, 5, 10)
B, SEED, DELTA_ACC_REL, DELTA_GAP, MLPERF = 2000, 20261012, 0.05, 0.03, 0.99

def parse_cond(c):
    m = re.match(r'(?P<model>.+?)__w-(?P<w>.+?)__kv-(?P<kv>.+?)__k(?P<k>3|5|10|cb)__(?P<lang>ko|en)$', c)
    return m.groupdict()

def liu_label(drop_pp):
    return '무손실' if drop_pp <= 1 else '보통' if drop_pp <= 3 else '위험'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--allow-missing-g1', action='store_true', help='G1 판정 전: 격차를 G2만으로 계산(예비, 결과표에 표시)')
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    # 사후 검수 삭제 문항(결정 74·80): 모든 RQ 분석에서 제외, 대체 없음
    _ex = P('configs', 'excluded_items.json')
    EXCL = set(json.load(open(_ex, encoding='utf-8'))['excluded_items']) if os.path.exists(_ex) else set()
    print(f'제외 문항 {len(EXCL)}개 (configs\\excluded_items.json)')
    g1p = P('runs', 'judge', 'g1_labels.jsonl')
    G1 = {}
    if os.path.exists(g1p):
        for r in load_jsonl(g1p):
            G1[(r['cond_id'], r['item_id'])] = r['G1']
    elif not a.allow_missing_g1:
        sys.exit('g1_labels.jsonl 없음 → 40_judge_g1.py 완료 후 실행 (예비 계산은 --allow-missing-g1)')
    g1_status = 'judged' if G1 else 'MISSING(G2만)'

    # ---------- 응답 단위 표 ----------
    S = {}   # cond -> {item: row}
    for f in sorted(glob.glob(P('runs', 'scores', '*', '*.jsonl'))):
        c = os.path.basename(f)[:-6]
        S[c] = {r['item_id']: r for r in load_jsonl(f) if r['item_id'] not in EXCL}

    def resp_vals(c, iid):
        r = S[c][iid]
        cor = bool(r['correct'])
        g2 = bool(r.get('G2')) if cor else False
        g2a = bool(r.get('G2_art')) if cor else False
        if cor and G1:
            assert (c, iid) in G1, f'G1 라벨 없음 {c} {iid}'
        g1 = bool(G1.get((c, iid), False)) if cor else False
        g3 = bool(r.get('cb_correct')) if cor else False
        return cor, g1, g2, g2a, g3

    # ---------- 조건별 지표 (T4-0) ----------
    rows0 = []
    for c in sorted(S):
        p = parse_cond(c)
        if p['k'] == 'cb':
            gen = [r for r in S[c].values() if r['type'] == 'general']
            rows0.append({**p, 'cond_id': c, 'n_general': len(gen), 'acc': np.mean([bool(r['correct']) for r in gen])})
            continue
        gen = [i for i, r in S[c].items() if r['type'] == 'general']
        V = np.array([resp_vals(c, i) for i in gen], dtype=float)
        cor, g1, g2, g2a, g3 = V.T
        gap = cor * np.maximum(g1, g2); gap_a = cor * np.maximum(g1, g2a)
        na = [r for r in S[c].values() if r['type'] == 'no_answer']
        cf = [r for r in S[c].values() if r['type'] == 'counterfactual']
        ans = [r for r in S[c].values() if r['type'] != 'no_answer']
        allr = list(S[c].values())
        nc = max(cor.sum(), 1)
        rows0.append({**p, 'cond_id': c, 'n_general': len(gen), 'acc': cor.mean(), 'gap': gap.mean(), 'gap_art': gap_a.mean(),
                      'G1_rate': (cor * g1).mean(), 'G2_rate': (cor * g2).mean(), 'gap_among_correct': gap.sum() / nc,
                      'G3_among_correct': (cor * g3).sum() / nc, 'gap_noG3': (gap * (1 - g3)).sum() / max(len(gen) - (cor * g3).sum(), 1),
                      'abstain_ok': np.mean([r['abstain'] for r in na]) if na else None,
                      'false_abstain_general': np.mean([S[c][i]['abstain'] for i in gen]),
                      'cf_follow': np.mean([r['cf_class'] == 'cf' for r in cf]) if cf else None,
                      'cf_original': np.mean([r['cf_class'] == 'original' for r in cf]) if cf else None,
                      'cf_both': np.mean([r['cf_class'] == 'both' for r in cf]) if cf else None,
                      'extract_fail': np.mean([r['extract_fail'] for r in ans]),
                      'irrelevant_cite_ratio': sum(r['n_cites_irrelevant'] for r in ans) / max(sum(r['n_cites'] for r in ans), 1),
                      'hit_max': np.mean([bool(r['hit_max_tokens']) for r in allr]),
                      'mean_n_out': np.mean([r['n_out'] or 0 for r in allr]), 'g1_status': g1_status})
    os.makedirs(P('results', 'tables'), exist_ok=True); os.makedirs(P('results', 'figures'), exist_ok=True)
    os.makedirs(P('results', 'stats'), exist_ok=True)
    keys = sorted({k for r in rows0 for k in r}, key=lambda k: (k not in ('cond_id', 'model', 'w', 'kv', 'k', 'lang'), k))
    with open(P('results', 'tables', 'T4-0_conditions.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows0:
            w.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    # ---------- 문항 × 조건 행렬 (k 통합: 문항별 k 3개 평균) ----------
    def mat(model, w, kv, lang, items):
        A = np.zeros((len(items), len(KS))); G = np.zeros_like(A); GA = np.zeros_like(A)
        for j, k in enumerate(KS):
            c = f'{model}__w-{w}__kv-{kv}__k{k}__{lang}'
            for i, iid in enumerate(items):
                cor, g1, g2, g2a, g3 = resp_vals(c, iid)
                A[i, j] = cor; G[i, j] = cor and (g1 or g2); GA[i, j] = cor and (g1 or g2a)
        return A, G, GA

    rng = np.random.default_rng(SEED)
    def boot_ci(x):   # x: 문항별 값 (짝지은 차이) → 2.5·97.5 백분위수
        n = len(x); idx = rng.integers(0, n, size=(B, n))
        m = x[idx].mean(axis=1)
        return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    out_stats = {'rules': '63', 'B': B, 'seed': SEED, 'g1_status': g1_status, 'excluded_items': sorted(EXCL), 'safe_bits': {}, 'kv': {}}
    for lang in ('ko', 'en'):
        rows1, fig = [], {}
        for model in MODELS:
            c0 = f'{model}__w-{BASE[model]}__kv-f16__k3__{lang}'
            items = sorted(i for i, r in S[c0].items() if r['type'] == 'general')
            A0, G0, _ = mat(model, BASE[model], 'f16', lang, items)
            a0, g0 = A0.mean(1), G0.mean(1)
            acc16, gap16 = a0.mean(), g0.mean()
            fig[model] = [(BASE[model], acc16, (None, None), gap16, (None, None))]
            seq = {'A': True, 'A_acc': True, 'N': True}; safe = {'A': '16bit만', 'A_acc': '16bit만', 'N': '16bit만'}
            prev = BASE[model]
            for lv in LEVELS:
                A1, G1m, _ = mat(model, lv, 'f16', lang, items)
                a1, g1v = A1.mean(1), G1m.mean(1)
                d_acc = a0 - a1; d_gap = g1v - g0
                ci_acc, ci_gap = boot_ci(d_acc), boot_ci(d_gap)
                acc_q, gap_q = a1.mean(), g1v.mean()
                pass_acc = ci_acc[1] <= DELTA_ACC_REL * acc16
                pass_gap = ci_gap[1] <= DELTA_GAP
                res = {'A': pass_acc and pass_gap, 'A_acc': pass_acc, 'N': acc_q >= MLPERF * acc16}
                for key in seq:
                    if seq[key] and res[key]:
                        safe[key] = lv
                    elif seq[key]:
                        seq[key] = False
                ca = boot_ci(a1); cg = boot_ci(g1v)
                fig[model].append((lv, acc_q, ca, gap_q, cg))
                rows1.append({'lang': lang, 'model': model, 'level': lv, 'n_items': len(items), 'acc16': acc16, 'acc': acc_q,
                              'acc_drop': d_acc.mean(), 'acc_drop_ci_lo': ci_acc[0], 'acc_drop_ci_hi': ci_acc[1],
                              'acc_tol': DELTA_ACC_REL * acc16, 'gap16': gap16, 'gap': gap_q, 'gap_inc': d_gap.mean(),
                              'gap_inc_ci_lo': ci_gap[0], 'gap_inc_ci_hi': ci_gap[1], 'recovery': acc_q / acc16 if acc16 else None,
                              'liu_label': liu_label(100 * d_acc.mean()), 'pass_N_mlperf': res['N'],
                              'pass_A_acc_only': res['A_acc'], 'pass_A_main': res['A'], 'g1_status': g1_status})
            out_stats['safe_bits'][f'{lang}/{model}'] = {'(가) 주 기준': safe['A'], '(가) 정확도 단독': safe['A_acc'],
                                                         '(나) MLPerf식': safe['N'], 'acc16': acc16, 'gap16': gap16}
        with open(P('results', 'tables', f'T4-1_safe_bits_{lang}.csv'), 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows1[0])); w.writeheader()
            for r in rows1:
                w.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
            f.write('\n')
            for model in MODELS:
                sb = out_stats['safe_bits'][f'{lang}/{model}']
                f.write(f"안전 비트,{model},(나) {sb['(나) MLPerf식']},(가) 정확도 단독 {sb['(가) 정확도 단독']},(가) 주 기준 {sb['(가) 주 기준']}\n")
        # 그림
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        from matplotlib import font_manager as _fm
        _have = {f.name for f in _fm.fontManager.ttflist}
        plt.rcParams['font.family'] = next((f for f in ('Malgun Gothic', 'NanumGothic', 'AppleGothic', 'Noto Sans CJK KR') if f in _have), 'DejaVu Sans')
        plt.rcParams['axes.unicode_minus'] = False
        fg, ax = plt.subplots(1, 2, figsize=(10, 4))
        for model in MODELS:
            pts = fig[model]; x = np.arange(len(pts))
            ax[0].plot(x, [p[1] for p in pts], marker='o', label=model)
            ax[1].plot(x, [p[3] for p in pts], marker='o', label=model)
            for i, p in enumerate(pts):
                if p[2][0] is not None:
                    ax[0].vlines(i, p[2][0], p[2][1], alpha=.4); ax[1].vlines(i, p[4][0], p[4][1], alpha=.4)
        for k_, t in enumerate(['정확도 (일반 문항)', '격차 G1∪G2 (일반 문항 전체 대비)']):
            ax[k_].set_xticks(range(6)); ax[k_].set_xticklabels(['16bit'] + LEVELS, rotation=30); ax[k_].set_title(t)
        ax[0].legend(fontsize=8); fg.suptitle(f'{lang} · k=3/5/10 통합 · 95% CI' + ('' if G1 else ' · G1 미판정(예비)'))
        fg.tight_layout(); fg.savefig(P('results', 'figures', f'F4-1_{lang}.png'), dpi=200); plt.close(fg)

    # ---------- RQ2: 한국어−영어 (같은 영어 부분집합 문항) ----------
    rows2 = []
    for model in MODELS:
        en_items = sorted(i for i, r in S[f'{model}__w-{BASE[model]}__kv-f16__k3__en'].items() if r['type'] == 'general')
        Ak0, Gk0, _ = mat(model, BASE[model], 'f16', 'ko', en_items); Ae0, Ge0, _ = mat(model, BASE[model], 'f16', 'en', en_items)
        for lv in LEVELS:
            Ak, Gk, _ = mat(model, lv, 'f16', 'ko', en_items); Ae, Ge, _ = mat(model, lv, 'f16', 'en', en_items)
            dd_gap = (Gk.mean(1) - Gk0.mean(1)) - (Ge.mean(1) - Ge0.mean(1))
            dd_acc = (Ak0.mean(1) - Ak.mean(1)) - (Ae0.mean(1) - Ae.mean(1))
            rows2.append({'model': model, 'level': lv, 'n_items': len(en_items),
                          'gap_inc_ko_minus_en': dd_gap.mean(), 'ci_lo': boot_ci(dd_gap)[0], 'ci_hi': boot_ci(dd_gap)[1],
                          'acc_drop_ko_minus_en': dd_acc.mean(), 'acc_ci_lo': boot_ci(dd_acc)[0], 'acc_ci_hi': boot_ci(dd_acc)[1]})
    with open(P('results', 'tables', 'T4-2_lang_interaction.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows2[0])); w.writeheader()
        for r in rows2: w.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    # ---------- RQ3: k별·형식별 변화량 (한국어) ----------
    rows3k, rows3f = [], []
    for model in MODELS:
        c0 = f'{model}__w-{BASE[model]}__kv-f16__k3__ko'
        items = sorted(i for i, r in S[c0].items() if r['type'] == 'general')
        fmt = np.array([S[c0][i]['format'] for i in items])
        A0, G0, _ = mat(model, BASE[model], 'f16', 'ko', items)
        for lv in LEVELS:
            A1, G1m, _ = mat(model, lv, 'f16', 'ko', items)
            for j, k in enumerate(KS):
                da, dg = A0[:, j] - A1[:, j], G1m[:, j] - G0[:, j]
                rows3k.append({'model': model, 'level': lv, 'k': k, 'acc16': A0[:, j].mean(), 'acc_drop': da.mean(),
                               'acc_ci_lo': boot_ci(da)[0], 'acc_ci_hi': boot_ci(da)[1], 'gap16': G0[:, j].mean(),
                               'gap_inc': dg.mean(), 'gap_ci_lo': boot_ci(dg)[0], 'gap_ci_hi': boot_ci(dg)[1]})
            for fm in sorted(set(fmt)):
                sel = fmt == fm
                da, dg = (A0 - A1)[sel].mean(1), (G1m - G0)[sel].mean(1)
                rows3f.append({'model': model, 'level': lv, 'format': fm, 'n_items': int(sel.sum()), 'acc_drop': da.mean(),
                               'acc_ci_lo': boot_ci(da)[0], 'acc_ci_hi': boot_ci(da)[1], 'gap_inc': dg.mean(),
                               'gap_ci_lo': boot_ci(dg)[0], 'gap_ci_hi': boot_ci(dg)[1]})
    for name, rr in (('T4-3_by_k.csv', rows3k), ('T4-3_by_format.csv', rows3f)):
        with open(P('results', 'tables', name), 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader()
            for r in rr: w.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    # ---------- RQ4: KV 조건 (Qwen3·Gemma, 63-⑨) ----------
    rows4 = []
    KVC = [('Q8_0', 'q8_0'), ('Q8_0', 'q4_0'), ('Q4_K_M', 'q4_0')]
    for lang in ('ko', 'en'):
        for model in ('qwen3-4b', 'gemma3-4b-it'):
            c0 = f'{model}__w-{BASE[model]}__kv-f16__k3__{lang}'
            items = sorted(i for i, r in S[c0].items() if r['type'] == 'general')
            A16, G16, _ = mat(model, BASE[model], 'f16', lang, items); acc16 = A16.mean()
            for wq, kv in KVC:
                Ak, Gk, _ = mat(model, wq, kv, lang, items); Af, Gf, _ = mat(model, wq, 'f16', lang, items)
                for ref, (Ar, Gr) in (('같은 가중치 KV F16', (Af, Gf)), ('16bit 기준', (A16, G16))):
                    da, dg = Ar.mean(1) - Ak.mean(1), Gk.mean(1) - Gr.mean(1)
                    cia, cig = boot_ci(da), boot_ci(dg)
                    tol = DELTA_ACC_REL * Ar.mean()
                    rows4.append({'lang': lang, 'model': model, 'weight': wq, 'kv': kv, 'reference': ref, 'acc_ref': Ar.mean(),
                                  'acc': Ak.mean(), 'acc_drop': da.mean(), 'acc_ci_hi': cia[1], 'acc_tol': tol,
                                  'gap_ref': Gr.mean(), 'gap': Gk.mean(), 'gap_inc': dg.mean(), 'gap_ci_hi': cig[1],
                                  'pass_A_acc_only': cia[1] <= tol, 'pass_A_main': cia[1] <= tol and cig[1] <= DELTA_GAP,
                                  'pass_N_mlperf': Ak.mean() >= MLPERF * Ar.mean()})
    with open(P('results', 'tables', 'T4-4_kv.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows4[0])); w.writeheader()
        for r in rows4: w.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    out_stats.update({'script_sha256': file_sha256(os.path.abspath(__file__)),
                      'g1_labels_sha256': file_sha256(g1p) if os.path.exists(g1p) else None,
                      'created': datetime.datetime.now().isoformat(timespec='seconds')})
    json.dump(out_stats, open(P('results', 'stats', 'analysis_meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2, default=float)
    print('G1:', g1_status)
    for k, v in out_stats['safe_bits'].items():
        print(f"{k}: (가) {v['(가) 주 기준']} | (가) 정확도 단독 {v['(가) 정확도 단독']} | (나) {v['(나) MLPerf식']}")

if __name__ == '__main__':
    main()
