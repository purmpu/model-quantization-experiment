# 57_review_sens.py — 논문 리뷰(10/18) 대응 민감도 분석. 새 생성 없음, 기존 채점·G1 라벨만 사용.
# 응답 정의·제외 문항·부트스트랩(2,000회, 시드 20261012, 문항 단위 짝지음, k 3개 평균)은 50_analyze.py와 같다.
#  R1 조 단위 G2(G2_art)로 다시 정한 안전 비트 수 (+ 항 단위 재현 확인)          → T5-1_safe_bits_art.csv
#  R2 정확도와 묶이지 않은 지표: 조건부 근거 오류율 P(G1∨G2 | 정답) = Σ격차/Σ정답,
#     근거까지 맞은 정답률 = 정확도 − 격차. 16bit 대비 변화와 2×2 상호작용, Holm        → T5-2_decoupled.csv
#  R3 G2 분해: G2a(인용을 읽었지만 틀림) / G2b(인용을 읽지 못함 = 추출 실패), 정답 응답 기준 → T5-3_g2_split.csv
#  R4 문서 형식별 변화를 조 단위 격차로 다시 계산 (한국어)                              → T5-4_format_art.csv
#  R5 효과가 0일 때 탈락할 확률(정규 근사): 1 − Φ(허용폭/SE − 1.96)                       → T5-5_null_fail.csv
#  R6 추출 실패 사례 분류 (Qwen3 한국어 16bit·Q4_K_M, 정답 응답)                        → T5-6_extract_fail_types.csv
import argparse, csv, glob, json, os, re, sys
from collections import Counter
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, file_sha256

LEVELS = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M']
BASE = {'qwen3-4b': 'BF16', 'gemma3-4b-it': 'BF16', 'exaone3.5-2.4b': 'F16'}
MODELS = ['qwen3-4b', 'exaone3.5-2.4b', 'gemma3-4b-it']
KS = (3, 5, 10)
B, SEED, DACC, DGAP = 2000, 20261012, 0.05, 0.03


def holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); adj = [0.0] * m; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def wcsv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    print('→', os.path.basename(path), len(rows), '행')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=r'C:\labex'); a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    _ex = P('configs', 'excluded_items.json')
    EXCL = set(json.load(open(_ex, encoding='utf-8'))['excluded_items']) if os.path.exists(_ex) else set()
    print(f'제외 문항 {len(EXCL)}개')
    G1 = {(r['cond_id'], r['item_id']): r['G1'] for r in load_jsonl(P('runs', 'judge', 'g1_labels.jsonl'))}
    S = {os.path.basename(f)[:-6]: {r['item_id']: r for r in load_jsonl(f) if r['item_id'] not in EXCL}
         for f in glob.glob(P('runs', 'scores', '*', '*.jsonl'))}

    def rv(c, iid):
        r = S[c][iid]; cor = bool(r['correct'])
        g1 = bool(G1.get((c, iid), False)) if cor else False
        g2 = bool(r.get('G2')) if cor else False
        g2art = bool(r.get('G2_art')) if cor else False
        ef = bool(r.get('extract_fail')) if cor else False
        return dict(cor=cor, gap=cor and (g1 or g2), gapA=cor and (g1 or g2art), g1=g1,
                    g2a=cor and g2 and not ef, g2b=cor and ef)

    def items_of(model, lang):
        c0 = f'{model}__w-{BASE[model]}__kv-f16__k3__{lang}'
        return sorted(i for i, r in S[c0].items() if r['type'] == 'general')

    def M(model, w, kv, lang, items, keys=('cor', 'gap', 'gapA', 'g1', 'g2a', 'g2b')):
        """문항 × k 합계 (k 3개) → dict key -> (문항별 합계 배열). 평균은 /3"""
        out = {k: np.zeros(len(items)) for k in keys}
        for k in KS:
            c = f'{model}__w-{w}__kv-{kv}__k{k}__{lang}'
            for i, iid in enumerate(items):
                v = rv(c, iid)
                for kk in keys:
                    out[kk][i] += v[kk]
        return out

    rng = np.random.default_rng(SEED)
    def boot_idx(n):
        return rng.integers(0, n, size=(B, n))
    def summ(boot, est):
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        p = min(1.0, max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / B))
        return est, lo, hi, p, float(boot.std(ddof=1))

    cache = {}
    def get(model, w, kv, lang):
        key = (model, w, kv, lang)
        if key not in cache:
            cache[key] = M(model, w, kv, lang, items_of(model, lang))
        return cache[key]

    # ---------- R1 + R5 ----------
    # 50_analyze.py와 난수 소비 순서를 똑같이 맞춘다: 언어 → 모델 → 수준마다 boot_ci 4회(Δ정확도, Δ격차, 정확도, 격차).
    # 조 단위 판정은 같은 시드로 한 번 더 돌리며 Δ격차 자리에 조 단위 격차를 넣는다 → 재표본이 항 단위와 같다.
    def r1_pass(key):
        g = np.random.default_rng(SEED); rows = []; safes = {}; ses = []
        def bci(x):
            n = len(x); idx = g.integers(0, n, size=(B, n)); m = x[idx].mean(axis=1)
            return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(m.std(ddof=1))
        for lang in ('ko', 'en'):
            for model in MODELS:
                X0 = get(model, BASE[model], 'f16', lang); n = len(X0['cor'])
                a0, g0 = X0['cor'] / 3, X0[key] / 3; acc16 = a0.mean()
                seq, safe = True, '16bit만'
                for lv in LEVELS:
                    X1 = get(model, lv, 'f16', lang); a1, g1 = X1['cor'] / 3, X1[key] / 3
                    ca, cg = bci(a0 - a1), bci(g1 - g0); bci(a1); bci(g1)
                    ok = ca[1] <= DACC * acc16 and cg[1] <= DGAP
                    if seq and ok: safe = lv
                    elif seq: seq = False
                    rows.append({'lang': lang, 'model': model, 'level': lv, 'gap_def': '항 단위(주)' if key == 'gap' else '조 단위',
                                 'gap_inc': (g1 - g0).mean(), 'gap_ci_lo': cg[0], 'gap_ci_hi': cg[1],
                                 'acc_drop': (a0 - a1).mean(), 'acc_ci_hi': ca[1], 'acc_tol': DACC * acc16, 'pass_A': ok})
                    ses.append((lang, model, lv, n, ca[2], DACC * acc16, cg[2], (g1 - g0).mean(), cg[1]))
                safes[(lang, model)] = safe
        return rows, safes, ses
    rh, sh, ses = r1_pass('gap'); ra, sa, _ = r1_pass('gapA')
    r1 = []
    for x, y in zip(rh, ra):
        r1 += [x, y]
    for (lang, model) in sh:
        r1.append({'lang': lang, 'model': model, 'level': '안전 비트', 'gap_def': f'항 단위 {sh[(lang, model)]} / 조 단위 {sa[(lang, model)]}',
                   'gap_inc': '', 'gap_ci_lo': '', 'gap_ci_hi': '', 'acc_drop': '', 'acc_ci_hi': '', 'acc_tol': '', 'pass_A': ''})
        print(f'  안전 비트 {lang} {model}: 항 단위 {sh[(lang, model)]}, 조 단위 {sa[(lang, model)]}')
    r5 = [{'lang': l, 'model': m, 'level': lv, 'n_items': n, 'se_acc_pp': 100 * sea, 'tol_acc_pp': 100 * tol,
           'p_fail_acc_if_zero': float(1 - norm.cdf(tol / sea - 1.96)) if sea > 0 else 0.0,
           'se_gap_pp': 100 * seg, 'tol_gap_pp': 100 * DGAP, 'p_fail_gap_if_zero': float(1 - norm.cdf(DGAP / seg - 1.96)) if seg > 0 else 0.0,
           'gap_inc_pp': 100 * gi, 'gap_ci_hi_pp': 100 * gh} for (l, m, lv, n, sea, tol, seg, gi, gh) in ses]
    wcsv(P('results', 'tables', 'T5-1_safe_bits_art.csv'), r1)
    wcsv(P('results', 'tables', 'T5-5_null_fail.csv'), r5)

    # ---------- R2 ----------
    fam = {}
    def add(f, **row): fam.setdefault(f, []).append(row)
    def cond_rate_boot(X, idx):  # Σgap/Σcor
        return X['gap'][idx].sum(1) / np.maximum(X['cor'][idx].sum(1), 1)
    for lang in ('ko', 'en'):
        for model in MODELS:
            X0 = get(model, BASE[model], 'f16', lang); n = len(X0['cor'])
            for lv in LEVELS:
                X1 = get(model, lv, 'f16', lang); idx = boot_idx(n)
                est = X1['gap'].sum() / X1['cor'].sum() - X0['gap'].sum() / X0['cor'].sum()
                bd = cond_rate_boot(X1, idx) - cond_rate_boot(X0, idx)
                e, lo, hi, p, _ = summ(bd, est)
                add(f'{lang}_condrate_inc', lang=lang, model=model, test=lv, base=X0['gap'].sum() / X0['cor'].sum(), est=e, lo=lo, hi=hi, p=p)
                d = ((X1['cor'] - X1['gap']) - (X0['cor'] - X0['gap'])) / 3
                e, lo, hi, p, _ = summ(d[idx].mean(1), d.mean())
                add(f'{lang}_grounded_correct_change', lang=lang, model=model, test=lv, base=(X0['cor'] - X0['gap']).mean() / 3, est=e, lo=lo, hi=hi, p=p)
        for model in ('qwen3-4b', 'gemma3-4b-it'):
            C = {(w, kv): get(model, w, kv, lang) for w in ('Q8_0', 'Q4_K_M') for kv in ('f16', 'q4_0')}
            n = len(C[('Q8_0', 'f16')]['cor']); idx = boot_idx(n)
            cr = {k: v['gap'].sum() / v['cor'].sum() for k, v in C.items()}
            est = (cr[('Q4_K_M', 'q4_0')] - cr[('Q4_K_M', 'f16')]) - (cr[('Q8_0', 'q4_0')] - cr[('Q8_0', 'f16')])
            bb = {k: cond_rate_boot(v, idx) for k, v in C.items()}
            bd = (bb[('Q4_K_M', 'q4_0')] - bb[('Q4_K_M', 'f16')]) - (bb[('Q8_0', 'q4_0')] - bb[('Q8_0', 'f16')])
            e, lo, hi, p, _ = summ(bd, est)
            add(f'{lang}_2x2', lang=lang, model=model, test='조건부 근거 오류율', base='', est=e, lo=lo, hi=hi, p=p)
            gc = {k: (v['cor'] - v['gap']) / 3 for k, v in C.items()}
            d = (gc[('Q4_K_M', 'q4_0')] - gc[('Q4_K_M', 'f16')]) - (gc[('Q8_0', 'q4_0')] - gc[('Q8_0', 'f16')])
            e, lo, hi, p, _ = summ(d[idx].mean(1), d.mean())
            add(f'{lang}_2x2', lang=lang, model=model, test='근거까지 맞은 정답률', base='', est=e, lo=lo, hi=hi, p=p)
            for (w, kv) in (('Q8_0', 'q4_0'), ('Q4_K_M', 'q4_0')):
                est = cr[(w, kv)] - cr[(w, 'f16')]; bd = bb[(w, kv)] - bb[(w, 'f16')]
                e, lo, hi, p, _ = summ(bd, est)
                add(f'{lang}_kv_condrate_inc', lang=lang, model=model, test=f'{w}/{kv} vs {w}/f16', base=cr[(w, 'f16')], est=e, lo=lo, hi=hi, p=p)
    r2 = []
    for f, rr in fam.items():
        for r, pa in zip(rr, holm([x['p'] for x in rr])):
            r2.append({'family': f, **r, 'p_holm': pa, 'sig_holm_05': pa < 0.05})
    wcsv(P('results', 'tables', 'T5-2_decoupled.csv'), r2)

    # ---------- R3 ----------
    r3 = []
    for lang in ('ko', 'en'):
        for model in MODELS:
            conds = [(BASE[model], 'f16')] + [(lv, 'f16') for lv in LEVELS]
            if model != 'exaone3.5-2.4b':
                conds += [('Q8_0', 'q8_0'), ('Q8_0', 'q4_0'), ('Q4_K_M', 'q4_0')]
            for (w, kv) in conds:
                X = get(model, w, kv, lang); n3 = 3 * len(X['cor'])
                r3.append({'lang': lang, 'model': model, 'weight': w, 'kv': kv, 'acc': X['cor'].sum() / n3, 'gap': X['gap'].sum() / n3,
                           'G1': X['g1'].sum() / n3, 'G2a_wrong_cite': X['g2a'].sum() / n3, 'G2b_unreadable': X['g2b'].sum() / n3,
                           'gap_art': X['gapA'].sum() / n3, 'cond_gap_rate': X['gap'].sum() / max(X['cor'].sum(), 1),
                           'grounded_correct': (X['cor'].sum() - X['gap'].sum()) / n3})
    wcsv(P('results', 'tables', 'T5-3_g2_split.csv'), r3)

    # ---------- R4 ----------
    r4 = []
    for model in MODELS:
        items = items_of(model, 'ko'); fmt = np.array([S[f'{model}__w-{BASE[model]}__kv-f16__k3__ko'][i]['format'] for i in items])
        X0 = get(model, BASE[model], 'f16', 'ko')
        for lv in LEVELS:
            X1 = get(model, lv, 'f16', 'ko')
            for fm in ('서술문', '조항형', '표'):
                m = fmt == fm
                for tag, key in (('항 단위', 'gap'), ('조 단위', 'gapA')):
                    d = ((X1[key] - X0[key]) / 3)[m]
                    e, lo, hi, p, _ = summ(d[boot_idx(len(d))].mean(1), d.mean())
                    r4.append({'model': model, 'level': lv, 'format': fm, 'n_items': int(m.sum()), 'gap_def': tag, 'gap_inc': e, 'ci_lo': lo, 'ci_hi': hi})
    wcsv(P('results', 'tables', 'T5-4_format_art.csv'), r4)

    # ---------- R6 ----------
    RE_DOC = re.compile(r'(문서\s*(번호\s*)?\d+)')
    RE_ART = re.compile(r'(제?\s*\d+\s*조|조항\s*제?\s*\d+|별\s*표\s*\d+|표\s*\d+)')
    RE_HANG = re.compile(r'([①-⑳]|제?\s*\d+\s*항)')
    r6, ex = [], {}
    for lv in ('BF16', 'Q4_K_M'):
        cnt = Counter(); exs = []
        for k in KS:
            c = f'qwen3-4b__w-{lv}__kv-f16__k{k}__ko'
            outs = {r['item_id']: r['output'] for r in load_jsonl(P('runs', 'main', 'qwen3-4b', c + '.jsonl'))}
            for iid, r in S[c].items():
                if r['type'] != 'general' or not r['correct'] or not r.get('extract_fail'):
                    continue
                o = outs.get(iid, '')
                tail = o[-160:]
                if not RE_DOC.search(o):
                    t = '문서 번호 없음'
                elif RE_ART.search(tail.split('문서', 1)[-1] if '문서' in tail else tail):
                    t = '조·별표 표기 있음(파서 미인식 후보)'
                elif RE_HANG.search(tail):
                    t = '항만 있음(조 번호 없음)'
                else:
                    t = '기타'
                cnt[t] += 1
                if t in ('조·별표 표기 있음(파서 미인식 후보)', '기타') and len(exs) < 15:
                    exs.append({'cond': c, 'item': iid, 'type': t, 'tail': tail})
        tot = sum(cnt.values())
        for t, v in cnt.most_common():
            r6.append({'model': 'qwen3-4b', 'level': lv, 'lang': 'ko', 'type': t, 'n': v, 'share': v / tot})
        ex[lv] = exs
    wcsv(P('results', 'tables', 'T5-6_extract_fail_types.csv'), r6)
    json.dump(ex, open(P('results', 'stats', 'T5-6_examples.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    json.dump({'B': B, 'seed': SEED, 'script_sha256': file_sha256(os.path.abspath(__file__)),
               'g1_labels_sha256': file_sha256(P('runs', 'judge', 'g1_labels.jsonl')), 'excluded_items': len(EXCL)},
              open(P('results', 'stats', 'review_sens_meta.json'), 'w', encoding='utf-8'), indent=2)


if __name__ == '__main__':
    main()
