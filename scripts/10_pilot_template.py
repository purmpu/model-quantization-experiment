# 10_pilot_template.py — 파일럿: 템플릿 선택 생성 (2026-10-14, 결정 ④·⑤·⑯·㊷)
#   후보 T1~T4 × 모델 3 × 16bit 기준 × 템플릿 선택용 30문항(pilot_k10) = 360건.
#   최대 생성 길이가 아직 미정(⑤)이므로 넉넉한 상한(기본 1024)으로 돌린다 → 같은 결과로 출력 길이 분포도 잰다.
#   (상한 1024 + 입력 최대 5,744 = 6,768 < 8,192)
#   출력만 만든다. 채점·선택은 11_pilot_select_template.py (선택 규칙은 결과를 보기 전에 고정).
#
# 사용 (PC, 콘다 ragex, GPU 단독 사용 — 다른 GPU 작업과 동시에 돌리지 않는다):
#   python scripts\10_pilot_template.py                     (세 모델 모두, 이어하기 지원)
#   python scripts\10_pilot_template.py --models exaone     (한 모델만)
#
# 10/14 추가(기본 동작은 그대로): 출력 길이 측정 등 다른 파일럿에도 같은 코드를 쓴다.
#   python scripts\10_pilot_template.py --weight Q3_K_M --templates selected --stage length_test   (결정 ⑤·㊼)
#   --weight: 16bit 대신 양자화본, --templates selected: configs\template_selected.json의 템플릿,
#   --stage: runs\pilot\ 아래 폴더 이름, --ngl: llama-fit-params 대신 GPU 층 수를 직접 지정
import argparse, datetime, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, load_clauses, render_docs, build_messages, TEMPLATE_IDS, file_sha256, package_versions
from llama_runner import (MODELS, gguf_path, cond_id, llama_commit, gpu_memory, fit_ngl, Server, check_vocab)

SEED = 20261012

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--models', nargs='+', default=['exaone', 'qwen3', 'gemma3'])   # 작은 모델부터
    ap.add_argument('--templates', nargs='+', default=list(TEMPLATE_IDS))
    ap.add_argument('--n-predict', type=int, default=1024)
    ap.add_argument('--ctx', type=int, default=8192)
    ap.add_argument('--port', type=int, default=8089)
    ap.add_argument('--weight', default=None, help='기본: 모델별 16bit 기준(BF16/F16)')
    ap.add_argument('--stage', default='template_select')
    ap.add_argument('--ngl', type=int, default=None)
    a = ap.parse_args()
    R = a.root
    P = lambda *x: os.path.join(R, *x)
    if a.templates == ['selected']:
        a.templates = [json.load(open(P('configs', 'template_selected.json'), encoding='utf-8'))['selected_template']]

    items = {it['item_id']: it for it in load_jsonl(P('data', 'evalset', 'pilot30.jsonl'))}
    ctxs = load_jsonl(P('data', 'contexts', 'pilot_k10.jsonl'))
    C = load_clauses([P('data', 'corpus'), P('data', 'corpus_pilot')], [P('data', 'counterfactual', 'CF_clauses_pilot.jsonl')])
    assert len(ctxs) == 30 and all(c['item_id'] in items for c in ctxs)
    commit = llama_commit(R)

    from transformers import AutoTokenizer
    out_dir = P('runs', 'pilot', a.stage)
    log_dir = P('logs'); os.makedirs(log_dir, exist_ok=True)
    total_t0 = time.time()

    for m in a.models:
        prefix, w16, hf_dir = MODELS[m]
        w16 = a.weight or w16
        gguf = gguf_path(P('models'), m, w16)
        tok = AutoTokenizer.from_pretrained(P('models', hf_dir), trust_remote_code=(m == 'exaone'))
        cid = cond_id(m, w16, 'f16', 10, 'ko')
        mdir = os.path.join(out_dir, prefix); os.makedirs(mdir, exist_ok=True)
        log_path = os.path.join(log_dir, f'{datetime.date.today():%Y%m%d}_10_pilot_{a.stage}_{prefix}_{w16}.log')

        # 해야 할 일 (이어하기: 이미 있는 item_id는 건너뜀)
        todo = {}
        for tid in a.templates:
            fp = os.path.join(mdir, f'{cid}__{tid}.jsonl')
            done = {json.loads(l)['item_id'] for l in open(fp, encoding='utf-8')} if os.path.exists(fp) else set()
            todo[tid] = [c for c in ctxs if c['item_id'] not in done]
        n_todo = sum(len(v) for v in todo.values())
        if n_todo == 0:
            print(f'[{m}] 이미 완료'); continue

        if a.ngl is None:
            ngl_args, fit_line = fit_ngl(gguf, a.ctx, 'f16', log_path)
        else:
            ngl_args, fit_line = ['-ngl', str(a.ngl)], f'(직접 지정) -ngl {a.ngl}'
        print(f'[{m}] {os.path.basename(gguf)}  fit: {fit_line}')
        srv = Server(gguf, a.ctx, 'f16', a.port, log_path, ngl_args, SEED)
        mem = gpu_memory()
        print(f'[{m}] 로드 {srv.load_sec}s, GPU {mem}')
        if 'used_mib' in mem and mem['used_mib'] > mem['total_mib'] - 200:
            print(f'[{m}] 경고: VRAM이 거의 가득 참 → Windows 공유 메모리로 넘쳐 느려질 수 있음. 로그 확인')

        try:
            first = True
            for tid in a.templates:
                fp = os.path.join(mdir, f'{cid}__{tid}.jsonl')
                meta_fp = fp.replace('.jsonl', '.meta.json')
                if not os.path.exists(meta_fp):
                    json.dump({'cond_id': cid, 'template_id': tid, 'stage': f'pilot/{a.stage}',
                               'llama_cpp_commit': commit, 'gguf': os.path.basename(gguf), 'gguf_bytes': os.path.getsize(gguf),
                               'command': srv.cmd, 'fit_line': fit_line, 'n_predict': a.n_predict,
                               'ctx': a.ctx, 'kv': 'f16', 'temperature': 0.0, 'top_k': 1, 'seed': SEED, 'cache_prompt': False,
                               'tokenizer': P('models', hf_dir), 'qwen3_enable_thinking': False if m == 'qwen3' else None,
                               'contexts': {P('data', 'contexts', 'pilot_k10.jsonl'): file_sha256(P('data', 'contexts', 'pilot_k10.jsonl'))},
                               'items': {P('data', 'evalset', 'pilot30.jsonl'): file_sha256(P('data', 'evalset', 'pilot30.jsonl'))},
                               'gpu_after_load': mem, 'load_sec': srv.load_sec,
                               'packages': package_versions(['transformers', 'torch']), 'python': sys.version.split()[0],
                               'script_sha256': file_sha256(os.path.abspath(__file__)),
                               'created': datetime.datetime.now().isoformat(timespec='seconds')},
                              open(meta_fp, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
                with open(fp, 'a', encoding='utf-8', newline='\n') as f:
                    for c in todo[tid]:
                        it = items[c['item_id']]
                        block = render_docs([C[i] for i in c['doc_order']])
                        msgs = build_messages(tid, m, block, it['question'])
                        kw = {'enable_thinking': False} if m == 'qwen3' else {}
                        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
                        ids = tok(text, add_special_tokens=False)['input_ids']
                        want = c['input_tokens_by_template'][m][tid]
                        if len(ids) != want:
                            srv.stop(); sys.exit(f'{c["context_id"]} {tid}: 입력 토큰 {len(ids)} ≠ 문맥 파일 기록 {want} (토크나이저·코드가 08 때와 다름)')
                        if first:
                            check_vocab(srv, tok, ids, log_path); first = False
                        r = srv.complete(ids, a.n_predict, SEED)
                        if r.get('tokens_evaluated') != len(ids):
                            srv.stop(); sys.exit(f'{c["context_id"]}: 서버가 받은 입력 {r.get("tokens_evaluated")} ≠ 보낸 입력 {len(ids)}')
                        tm = r.get('timings', {})
                        row = {'cond_id': cid, 'template_id': tid, 'item_id': c['item_id'], 'context_id': c['context_id'],
                               'output': r['content'], 'out_tokens': r.get('tokens'),
                               'n_in': len(ids), 'n_out': r.get('tokens_predicted'),
                               'hit_max_tokens': r.get('stop_type') == 'limit', 'stop_type': r.get('stop_type'),
                               'prompt_ms': tm.get('prompt_ms'), 'predicted_ms': tm.get('predicted_ms'),
                               'predicted_per_second': tm.get('predicted_per_second'), 'sec': r['_wall_sec'],
                               'seed': SEED, 'ts': datetime.datetime.now().isoformat(timespec='seconds')}
                        f.write(json.dumps(row, ensure_ascii=False) + '\n'); f.flush()
                        print(f'[{m}] {tid} {c["item_id"]} in={len(ids)} out={row["n_out"]} {row["stop_type"]} {row["sec"]}s')
        finally:
            srv.stop()
    print(f'끝. 전체 {round((time.time()-total_t0)/60, 1)}분')

if __name__ == '__main__':
    main()
