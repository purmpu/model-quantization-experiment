# 12_pilot_bench.py — 파일럿: llama-bench로 조건별 속도·VRAM 측정 (2026-10-14, 결정 ③·판단 ②)
#   대상: 모델 3 × (가중치 6 × KV f16) + 모델 3 × (가중치 Q8_0·Q4_K_M × KV q8_0·q4_0) = 30조합
#   측정: 입력 처리(pp 3000토큰), 생성(tg 64토큰), 입력+생성(pg 3000+64), 반복 3회, -fa on
#         실행 중 nvidia-smi로 VRAM 최댓값 기록. 16bit Qwen3·Gemma는 파일럿 생성과 같은 -ngl(llama-fit-params 결과)을 쓴다.
#   용도: 판단 ②(작업량 재계산), 결정 ③(EXAONE KV q4_0이 급격히 느려지는지), 3.1절·부록 표 T3-3.
# 사용 (PC, GPU 단독):  python scripts\12_pilot_bench.py      (이어하기: 끝난 조합은 건너뜀)
import argparse, csv, datetime, json, os, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llama_runner import LLAMA_BIN, MODELS, gguf_path, fit_ngl, llama_commit

WEIGHTS = ['16bit', 'Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M']

def combos():
    out = []
    for m in ('exaone', 'qwen3', 'gemma3'):
        for w in WEIGHTS:
            out.append((m, w, 'f16'))
        for w in ('Q8_0', 'Q4_K_M'):
            for kv in ('q8_0', 'q4_0'):
                out.append((m, w, kv))
    return out

class VramPeak(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.peak = 0; self.stop = False
    def run(self):
        while not self.stop:
            try:
                o = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
                self.peak = max(self.peak, int(o))
            except Exception:
                pass
            time.sleep(0.5)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--p', type=int, default=3000)
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--reps', type=int, default=3)
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    out_dir = P('runs', 'pilot', 'bench'); os.makedirs(out_dir, exist_ok=True)
    out_fp = os.path.join(out_dir, 'bench.jsonl')
    log_path = P('logs', f'{datetime.date.today():%Y%m%d}_12_pilot_bench.log'); os.makedirs(P('logs'), exist_ok=True)
    done = set()
    if os.path.exists(out_fp):
        for l in open(out_fp, encoding='utf-8'):
            r = json.loads(l); done.add((r['model'], r['weight'], r['kv']))
    base = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                          capture_output=True, text=True).stdout.strip().splitlines()[0]
    print('유휴 VRAM 사용량(MiB):', base)
    ngl_cache = {}
    for m, w, kv in combos():
        if (m, w, kv) in done:
            continue
        weight = MODELS[m][1] if w == '16bit' else w
        gguf = gguf_path(P('models'), m, weight)
        if w == '16bit' and m != 'exaone':
            if m not in ngl_cache:
                extra, _ = fit_ngl(gguf, 8192, 'f16', log_path)
                ngl_cache[m] = extra[extra.index('-ngl') + 1]
            ngl = ngl_cache[m]
        else:
            ngl = '99'
        cmd = [os.path.join(LLAMA_BIN, 'llama-bench.exe'), '-m', gguf, '-p', str(a.p), '-n', str(a.n),
               '-pg', f'{a.p},{a.n}', '-r', str(a.reps), '-fa', 'on', '-ctk', kv, '-ctv', kv, '-ngl', ngl, '-o', 'json']
        mon = VramPeak(); mon.start()
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        mon.stop = True; mon.join()
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write('### ' + subprocess.list2cmdline(cmd) + '\n' + r.stderr[-4000:] + '\n')
        if r.returncode != 0:
            print(f'[{m} {w} kv={kv}] 실패 (로그 {log_path})'); continue
        tests = json.loads(r.stdout)
        row = {'model': MODELS[m][0], 'weight': weight, 'kv': kv, 'ngl': ngl, 'gguf_bytes': os.path.getsize(gguf),
               'vram_peak_mib': mon.peak, 'vram_idle_mib': int(base), 'wall_sec': round(time.time() - t0, 1),
               'tests': [{'n_prompt': t['n_prompt'], 'n_gen': t['n_gen'], 'avg_ts': t['avg_ts'], 'stddev_ts': t['stddev_ts'],
                          'avg_ns': t['avg_ns']} for t in tests],
               'cmd': cmd, 'llama_cpp_commit': llama_commit(a.root), 'ts': datetime.datetime.now().isoformat(timespec='seconds')}
        with open(out_fp, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        pp = next(t['avg_ts'] for t in tests if t['n_gen'] == 0)
        tg = next(t['avg_ts'] for t in tests if t['n_prompt'] == 0)
        print(f'[{MODELS[m][0]} {weight} kv={kv} ngl={ngl}] pp {pp:.0f} tok/s, tg {tg:.1f} tok/s, VRAM 최대 {mon.peak}MiB')

    # 표 T3-3
    rows = [json.loads(l) for l in open(out_fp, encoding='utf-8')]
    os.makedirs(P('results', 'tables'), exist_ok=True)
    with open(P('results', 'tables', 'T3-3_bench.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['model', 'weight', 'kv', 'ngl', 'pp_tok_s', 'tg_tok_s', 'pg_sec', 'vram_peak_mib', 'gguf_gib'])
        for r in rows:
            t = {(x['n_prompt'], x['n_gen']): x for x in r['tests']}
            pp = t[(a.p, 0)]['avg_ts']; tg = t[(0, a.n)]['avg_ts']; pg = t[(a.p, a.n)]['avg_ns'] / 1e9
            wr.writerow([r['model'], r['weight'], r['kv'], r['ngl'], round(pp, 1), round(tg, 2), round(pg, 2),
                         r['vram_peak_mib'], round(r['gguf_bytes'] / 2**30, 2)])
    print('표:', P('results', 'tables', 'T3-3_bench.csv'))

if __name__ == '__main__':
    main()
