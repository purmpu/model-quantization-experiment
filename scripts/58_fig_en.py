# 58_fig_en.py — 그림 4-1을 학과 양식(표·그림 영문)에 맞춰 영문 라벨로 다시 그린다 (2026-11-16)
# 계산은 50_analyze.py의 RQ1 부분과 같다: 같은 입력, 같은 부트스트랩 호출 순서(시드 20261012) → 같은 점·구간.
# 확인: 계산한 판정표 값이 results\tables\T4-1_safe_bits_{ko,en}.csv와 같은지 비교해 다르면 멈춘다.
# 입력: runs\scores\*\*__kv-f16__k{3,5,10}__{ko,en}.jsonl, runs\judge\g1_labels.jsonl, configs\excluded_items.json
# 출력: results\figures\Fig1_ko_en.png, Fig2_en_en.png (300 dpi, 학과 양식 단 너비 81mm / 쪽 너비 170mm용)
import argparse, csv, glob, json, os, sys
import numpy as np

LEVELS = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M']
BASE = {'qwen3-4b': 'BF16', 'gemma3-4b-it': 'BF16', 'exaone3.5-2.4b': 'F16'}
MODELS = ['qwen3-4b', 'exaone3.5-2.4b', 'gemma3-4b-it']
NAMES = {'qwen3-4b': 'Qwen3-4B', 'exaone3.5-2.4b': 'EXAONE 3.5 2.4B', 'gemma3-4b-it': 'Gemma 3 4B'}
KS = (3, 5, 10)
B, SEED = 2000, 20261012


def load_jsonl(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    out = a.out or P('results', 'figures')
    EXCL = set(json.load(open(P('configs', 'excluded_items.json'), encoding='utf-8'))['excluded_items'])
    G1 = {(r['cond_id'], r['item_id']): r['G1'] for r in load_jsonl(P('runs', 'judge', 'g1_labels.jsonl'))}
    S = {}
    for f in sorted(glob.glob(P('runs', 'scores', '*', '*__kv-f16__k*__*.jsonl'))):
        c = os.path.basename(f)[:-6]
        if '__kcb__' in c:
            continue
        S[c] = {r['item_id']: r for r in load_jsonl(f) if r['item_id'] not in EXCL}

    def resp(c, iid):
        r = S[c][iid]
        cor = bool(r['correct'])
        g2 = bool(r.get('G2')) if cor else False
        g1 = bool(G1[(c, iid)]) if cor else False
        return cor, cor and (g1 or g2)

    def mat(model, w, lang, items):
        A = np.zeros((len(items), len(KS))); G = np.zeros_like(A)
        for j, k in enumerate(KS):
            c = f'{model}__w-{w}__kv-f16__k{k}__{lang}'
            for i, iid in enumerate(items):
                A[i, j], G[i, j] = resp(c, iid)
        return A, G

    rng = np.random.default_rng(SEED)

    def boot_ci(x):
        n = len(x); idx = rng.integers(0, n, size=(B, n))
        m = x[idx].mean(axis=1)
        return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5,
                         'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7})
    colors = {'qwen3-4b': '#1f6fb2', 'exaone3.5-2.4b': '#d9711c', 'gemma3-4b-it': '#2f9a48'}
    markers = {'qwen3-4b': 'o', 'exaone3.5-2.4b': 's', 'gemma3-4b-it': '^'}
    report = []
    for lang, fname in (('ko', 'Fig1_ko_en.png'), ('en', 'Fig2_en_en.png')):
        ref = {(r['model'], r['level']): r for r in csv.DictReader(open(P('results', 'tables', f'T4-1_safe_bits_{lang}.csv'), encoding='utf-8-sig'))
               if r.get('level') in LEVELS}
        fig = {}
        for model in MODELS:
            c0 = f'{model}__w-{BASE[model]}__kv-f16__k3__{lang}'
            items = sorted(i for i, r in S[c0].items() if r['type'] == 'general')
            A0, G0 = mat(model, BASE[model], lang, items)
            a0, g0 = A0.mean(1), G0.mean(1)
            fig[model] = [(a0.mean(), None, g0.mean(), None)]
            for lv in LEVELS:
                A1, Gm = mat(model, lv, lang, items)
                a1, g1v = A1.mean(1), Gm.mean(1)
                ci_acc, ci_gap = boot_ci(a0 - a1), boot_ci(g1v - g0)   # 50_analyze.py와 같은 호출 순서
                ca, cg = boot_ci(a1), boot_ci(g1v)
                fig[model].append((a1.mean(), ca, g1v.mean(), cg))
                r = ref[(model, lv)]
                chk = [(float(r['acc']), a1.mean()), (float(r['gap']), g1v.mean()),
                       (float(r['acc_drop_ci_hi']), ci_acc[1]), (float(r['gap_inc_ci_hi']), ci_gap[1])]
                bad = [(x, y) for x, y in chk if abs(x - round(y, 4)) > 1e-4]
                report.append((lang, model, lv, 'OK' if not bad else f'MISMATCH {bad}'))
        fg, ax = plt.subplots(1, 2, figsize=(170 / 25.4, 62 / 25.4))
        xl = ['16-bit'] + LEVELS
        for model in MODELS:
            pts = fig[model]; x = np.arange(len(pts)) + {'qwen3-4b': -0.1, 'exaone3.5-2.4b': 0.0, 'gemma3-4b-it': 0.1}[model]   # 겹침 방지
            for k_, (vi, ci) in enumerate(((0, 1), (2, 3))):
                y = [100 * p[vi] for p in pts]
                lo = [0] + [100 * (p[vi] - p[ci][0]) for p in pts[1:]]
                hi = [0] + [100 * (p[ci][1] - p[vi]) for p in pts[1:]]
                ax[k_].errorbar(x, y, yerr=[lo, hi], color=colors[model], marker=markers[model], ms=3.5, lw=1.1,
                                elinewidth=0.8, capsize=2, label=NAMES[model])
        ax[0].set_title('(a) Accuracy'); ax[0].set_ylabel('Accuracy (%)')
        ax[1].set_title('(b) Accuracy-faithfulness gap (G1 ∪ G2)'); ax[1].set_ylabel('Gap (% of all responses)')
        for a_ in ax:
            a_.set_xticks(range(6)); a_.set_xticklabels(xl, rotation=30); a_.set_xlabel('Weight quantization level')
            a_.grid(axis='y', lw=0.4, alpha=0.4)
            for s in ('top', 'right'):
                a_.spines[s].set_visible(False)
        h, l = ax[0].get_legend_handles_labels()
        fg.legend(h, l, frameon=False, loc='upper center', ncol=3)
        fg.tight_layout(rect=(0, 0, 1, 0.92))
        os.makedirs(out, exist_ok=True)
        fg.savefig(os.path.join(out, fname), dpi=300); plt.close(fg)
    bad = [r for r in report if r[3] != 'OK']
    print(f'T4-1 대조: {len(report) - len(bad)}/{len(report)} 일치')
    for r in bad:
        print(r)
    if bad:
        sys.exit(1)


if __name__ == '__main__':
    main()
