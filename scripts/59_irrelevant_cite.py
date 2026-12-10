# 59_irrelevant_cite.py — 무관 인용 비율의 비트 수준별 변화 (2026-11-30, 결정 91, 4.1절 보조 지표)
# 입력: runs\scores\*\*.jsonl (30_score_rules.py), configs\excluded_items.json
# 출력: results\tables\T4-5_irrelevant_cite.csv, results\stats\irrelevant_cite_meta.json
# 정의(30_score_rules.py의 n_cites·n_cites_irrelevant 그대로):
#   인용 = 문서 번호 + (조 또는 별표)를 읽어 낸 인용. 무관 인용 = 정답 근거와 조 단위로도 맞지 않는 인용
#   무관 인용 비율 = Σ무관 인용 / Σ인용 (응답 전체의 인용을 합친 비율)
# 규칙(50·55와 같음): 일반 문항, 사후 검수 제외 문항 제외, k=3/5/10 통합, 가중치 조건(KV F16)
#   16bit 기준과 문항 단위 짝지은 부트스트랩 2,000회(시드 20261012), 백분위수 95% 구간
#   p = 2·min(P(d≤0), P(d≥0)), 하한 1/B, Holm 계열 = 언어 하나(모델 3 × 수준 5 = 15개 검정)
# 판정(안전 비트 수·H1)에는 쓰지 않는 보조 지표. 검정 방식은 결과(T4-0)를 본 뒤 정했다.
import argparse, csv, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, file_sha256

LEVELS = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M']
BASE = {'qwen3-4b': 'BF16', 'gemma3-4b-it': 'BF16', 'exaone3.5-2.4b': 'F16'}
MODELS = ['qwen3-4b', 'exaone3.5-2.4b', 'gemma3-4b-it']
KS = (3, 5, 10)
B, SEED = 2000, 20261012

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
    _ex = P('configs', 'excluded_items.json')
    EXCL = set(json.load(open(_ex, encoding='utf-8'))['excluded_items']) if os.path.exists(_ex) else set()
    print(f'제외 문항 {len(EXCL)}개')
    S = {os.path.basename(f)[:-6]: {r['item_id']: r for r in load_jsonl(f) if r['item_id'] not in EXCL}
         for f in glob.glob(P('runs', 'scores', '*', '*.jsonl'))}

    def per_item(model, w, lang, items):
        """문항별 (무관 인용 수, 인용 수, 응답 수) — k 3개 합"""
        irr = np.zeros(len(items)); cit = np.zeros(len(items))
        for k in KS:
            c = f'{model}__w-{w}__kv-f16__k{k}__{lang}'
            for i, iid in enumerate(items):
                r = S[c][iid]; irr[i] += r['n_cites_irrelevant']; cit[i] += r['n_cites']
        return irr, cit

    rng = np.random.default_rng(SEED)
    rows = []
    for lang in ('ko', 'en'):
        fam = []
        for model in MODELS:
            c0 = f'{model}__w-{BASE[model]}__kv-f16__k3__{lang}'
            items = sorted(i for i, r in S[c0].items() if r['type'] == 'general')
            n = len(items); nresp = n * len(KS)
            i0, c0_ = per_item(model, BASE[model], lang, items)
            r0 = i0.sum() / c0_.sum()
            rows.append({'lang': lang, 'model': model, 'level': BASE[model], 'n_items': n, 'n_cites': int(c0_.sum()),
                         'cites_per_resp': c0_.sum() / nresp, 'irr_ratio': r0, 'diff': None, 'lo': None, 'hi': None, 'p': None})
            for lv in LEVELS:
                i1, c1 = per_item(model, lv, lang, items)
                r1 = i1.sum() / c1.sum()
                idx = rng.integers(0, n, size=(B, n))
                d = i1[idx].sum(1) / c1[idx].sum(1) - i0[idx].sum(1) / c0_[idx].sum(1)
                p = min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B))
                row = {'lang': lang, 'model': model, 'level': lv, 'n_items': n, 'n_cites': int(c1.sum()),
                       'cites_per_resp': c1.sum() / nresp, 'irr_ratio': r1, 'diff': r1 - r0,
                       'lo': float(np.percentile(d, 2.5)), 'hi': float(np.percentile(d, 97.5)), 'p': p}
                rows.append(row); fam.append(row)
        for row, pa in zip(fam, holm([r['p'] for r in fam])):
            row['p_holm'] = pa; row['sig_holm_05'] = pa < 0.05
    os.makedirs(P('results', 'tables'), exist_ok=True); os.makedirs(P('results', 'stats'), exist_ok=True)
    keys = ['lang', 'model', 'level', 'n_items', 'n_cites', 'cites_per_resp', 'irr_ratio', 'diff', 'lo', 'hi', 'p', 'p_holm', 'sig_holm_05']
    with open(P('results', 'tables', 'T4-5_irrelevant_cite.csv'), 'w', encoding='utf-8-sig', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 5) if isinstance(r.get(k), float) else r.get(k)) for k in keys})
    json.dump({'B': B, 'seed': SEED, 'script_sha256': file_sha256(os.path.abspath(__file__)), 'excluded_items': len(EXCL)},
              open(P('results', 'stats', 'irrelevant_cite_meta.json'), 'w', encoding='utf-8'), indent=2)
    print('→ T4-5_irrelevant_cite.csv')

if __name__ == '__main__':
    main()
