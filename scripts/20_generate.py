# 20_generate.py — 본 실험 생성 (2026-10-15, 결정 51·㊻·㊽·㊾·57·60)
# 단계(--stages, 기본은 아래 순서 전부):
#   main    한국어 RAG, 모델 3 × 가중치 6 × KV f16 × k 3/5/10 × 500        = 27,000
#   en      영어 RAG,   모델 3 × 가중치 6 × KV f16 × k 3/5/10 × 150        =  8,100
#   kv      한국어 RAG, Qwen3·Gemma × {Q8_0/q8_0, Q8_0/q4_0, Q4_K_M/q4_0} × k × 500 = 9,000
#           (Q8_0/q8_0·Q8_0/q4_0 = KV 3수준의 q8_0·q4_0, Q4_K_M/q4_0 = 2×2 보강. f16 쪽은 main 결과를 씀. EXAONE 제외 ㊾)
#   en_kv   영어 RAG,   같은 KV 3조건 × 2모델 × k × 150                   =  2,700
#   cb      closed-book 한국어 500 + 영어 150, 모델 3 × 가중치 6 (KV f16)   = 11,700
#           → configs\closed_book_prompt.json(결정 61)이 있어야 돈다. 없으면 건너뜀
# 공통: 템플릿 T1(configs\template_selected.json), 최대 생성 1024(㊽), 온도 0·top_k 1·시드 20261012, 문맥 8192,
#       -fa on, llama-fit-params로 -ngl, 토큰 ID 입력(08·09가 센 입력 토큰과 같은지 매번 확인), 이어하기.
# 출력: runs\main\{모델}\{cond_id}.jsonl (+ .meta.json). cond_id = 모델__w-가중치__kv-KV__k{3|5|10|cb}__{ko|en}
# 사용 (PC, 콘다 ragex, GPU 단독 — 생성 중에는 다른 GPU·대용량 RAM 작업을 돌리지 않는다):
#   python scripts\20_generate.py --dry-run                 (계획·남은 건수만 출력)
#   python scripts\20_generate.py                           (전부, 중단 후 다시 실행하면 이어서)
#   python scripts\20_generate.py --stages main --models exaone --weights Q8_0
import argparse, datetime, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, load_clauses, render_docs, build_messages, file_sha256, package_versions, TPL_S_EX
from llama_runner import MODELS, gguf_path, cond_id, llama_commit, gpu_memory, fit_ngl, Server, check_vocab

SEED = 20261012
WEIGHTS = ['16', 'Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M']   # '16' = 모델별 16bit 기준(BF16/F16)
KV_CONDS = [('Q8_0', 'q8_0'), ('Q8_0', 'q4_0'), ('Q4_K_M', 'q4_0')]
STAGES = ['main', 'en', 'kv', 'en_kv', 'cb']

def w_name(m, w):
    return MODELS[m][1] if w == '16' else w

def plan(a):
    """서버 설정(모델, 가중치, KV)별로 할 일 목록 [(stage, lang, k)]. 순서 = 단계 순서 → 서버는 단계 안에서 모델·가중치 순."""
    jobs = []   # (stage, m, weight, kv, lang, k)
    for st in a.stages:
        if st in ('main', 'en', 'cb'):
            lang_list = {'main': ['ko'], 'en': ['en'], 'cb': ['ko', 'en']}[st]
            for m in a.models:
                for w in a.weights:
                    for lang in lang_list:
                        for k in (['cb'] if st == 'cb' else a.k):
                            jobs.append((st, m, w_name(m, w), 'f16', lang, k))
        else:
            lang = 'ko' if st == 'kv' else 'en'
            for m in a.models:
                if m == 'exaone':
                    continue   # ㊾ EXAONE은 양자화 KV 불가
                for w, kv in KV_CONDS:
                    if w not in [w_name(m, x) for x in a.weights]:
                        continue
                    for k in a.k:
                        jobs.append((st, m, w, kv, lang, k))
    # 같은 단계 안에서 같은 서버 설정끼리 묶는다
    groups, order = {}, []
    for j in jobs:
        key = (j[0], j[1], j[2], j[3])
        if key not in groups:
            groups[key] = []; order.append(key)
        groups[key].append((j[4], j[5]))
    return [(key, groups[key]) for key in order]

def cb_messages(cfg, m, question, lang):
    inst = cfg[lang]
    system = (TPL_S_EX + '\n\n' + inst) if m == 'exaone' else inst
    q = (f'질문: {question}' if lang == 'ko' else f'Question: {question}')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': q}]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--stages', nargs='+', default=STAGES, choices=STAGES)
    ap.add_argument('--models', nargs='+', default=['exaone', 'qwen3', 'gemma3'])
    ap.add_argument('--weights', nargs='+', default=WEIGHTS, help="16 = 16bit 기준")
    ap.add_argument('--k', nargs='+', type=int, default=[3, 5, 10])
    ap.add_argument('--n-predict', type=int, default=1024)
    ap.add_argument('--ctx', type=int, default=8192)
    ap.add_argument('--port', type=int, default=8090)
    ap.add_argument('--ngl', type=int, default=None, help='llama-fit-params 대신 직접 지정(모든 서버에 적용)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    R = a.root
    P = lambda *x: os.path.join(R, *x)

    tpl = json.load(open(P('configs', 'template_selected.json'), encoding='utf-8'))['selected_template']
    assert tpl == 'T1', tpl
    cb_path = P('configs', 'closed_book_prompt.json')
    cb_cfg = json.load(open(cb_path, encoding='utf-8')) if os.path.exists(cb_path) else None
    if 'cb' in a.stages and cb_cfg is None:
        print('※ configs\\closed_book_prompt.json 없음 → cb 단계 건너뜀 (결정 61 대기)')
        a.stages = [s for s in a.stages if s != 'cb']

    data = {
        'ko': {'items': P('data', 'evalset', 'items_ko.jsonl'), 'ctx': P('data', 'contexts', 'ko_k{k}.jsonl')},
        'en': {'items': P('data', 'evalset', 'items_en.jsonl'), 'ctx': P('data', 'contexts', 'en_k{k}.jsonl')},
    }
    items = {L: {x['item_id']: x for x in load_jsonl(d['items'])} for L, d in data.items()}
    assert len(items['ko']) == 500 and len(items['en']) == 150, {L: len(v) for L, v in items.items()}
    ctxs = {L: {k: load_jsonl(d['ctx'].format(k=k)) for k in a.k} for L, d in data.items()}
    for L in ctxs:
        for k in a.k:
            assert len(ctxs[L][k]) == len(items[L]), (L, k)
    Cko = load_clauses([P('data', 'corpus')], [P('data', 'counterfactual', 'CF_clauses_main.jsonl')])
    Cen = {r['clause_id']: r for r in load_jsonl(P('data', 'corpus_en', 'clauses.jsonl'))}
    clauses = {'ko': Cko, 'en': Cen}
    hashes = {p: file_sha256(p) for L, d in data.items() for p in [d['items']] + [d['ctx'].format(k=k) for k in a.k]}
    hashes[P('data', 'corpus_en', 'clauses.jsonl')] = file_sha256(P('data', 'corpus_en', 'clauses.jsonl'))
    if cb_cfg:
        hashes[cb_path] = file_sha256(cb_path)

    out_root = P('runs', 'main')
    def out_file(m, cid):
        d = os.path.join(out_root, MODELS[m][0]); os.makedirs(d, exist_ok=True)
        return os.path.join(d, cid + '.jsonl')
    def done_ids(fp):
        if not os.path.exists(fp):
            return set()
        s = set()
        with open(fp, encoding='utf-8') as f:
            for l in f:
                try:
                    s.add(json.loads(l)['item_id'])
                except Exception:
                    pass   # 중단으로 잘린 마지막 줄은 다시 생성
        return s

    P_ = plan(a)
    total_todo, rows = 0, []
    for (st, m, w, kv), tasks in P_:
        n = 0
        for lang, k in tasks:
            cid = cond_id(m, w, kv, k, lang)
            n += len(items[lang]) - len(done_ids(out_file(m, cid)) & set(items[lang]))
        rows.append((st, m, w, kv, len(tasks), n)); total_todo += n
    print(f'{"단계":6} {"모델":7} {"가중치":7} {"KV":5} 파일 남은건수')
    for r in rows:
        print(f'{r[0]:6} {r[1]:7} {r[2]:7} {r[3]:5} {r[4]:4} {r[5]}')
    print('남은 생성 합계:', total_todo)
    if a.dry_run or total_todo == 0:
        return

    from transformers import AutoTokenizer
    toks = {}
    commit = llama_commit(R)
    log_dir = P('logs'); os.makedirs(log_dir, exist_ok=True)
    t_all, n_all = time.time(), 0
    for (st, m, w, kv), tasks in P_:
        work = []
        for lang, k in tasks:
            cid = cond_id(m, w, kv, k, lang)
            fp = out_file(m, cid)
            done = done_ids(fp)
            todo = [x for x in items[lang] if x not in done]
            if todo:
                work.append((lang, k, cid, fp, todo))
        if not work:
            continue
        if m not in toks:
            toks[m] = AutoTokenizer.from_pretrained(P('models', MODELS[m][2]), trust_remote_code=(m == 'exaone'))
        tok = toks[m]
        gguf = gguf_path(P('models'), m, w)
        log_path = os.path.join(log_dir, f'{datetime.date.today():%Y%m%d}_20_{MODELS[m][0]}_{w}_kv-{kv}.log')
        if a.ngl is None:
            ngl_args, fit_line = fit_ngl(gguf, a.ctx, kv, log_path)
        else:
            ngl_args, fit_line = ['-ngl', str(a.ngl)], f'(직접 지정) -ngl {a.ngl}'
        print(f'\n[{st}] {os.path.basename(gguf)} KV {kv}  fit: {fit_line}')
        srv = Server(gguf, a.ctx, kv, a.port, log_path, ngl_args, SEED)
        mem = gpu_memory()
        print(f'  로드 {srv.load_sec}s, GPU {mem}')
        try:
            first = True
            for lang, k, cid, fp, todo in work:
                meta_fp = fp.replace('.jsonl', '.meta.json')
                if not os.path.exists(meta_fp):
                    json.dump({'cond_id': cid, 'stage': st, 'template_id': tpl if k != 'cb' else 'closed_book',
                               'closed_book_prompt': cb_cfg if k == 'cb' else None,
                               'model': m, 'weight': w, 'kv': kv, 'k': k, 'lang': lang,
                               'llama_cpp_commit': commit, 'gguf': os.path.basename(gguf), 'gguf_bytes': os.path.getsize(gguf),
                               'command': srv.cmd, 'fit_line': fit_line, 'n_predict': a.n_predict, 'ctx': a.ctx,
                               'temperature': 0.0, 'top_k': 1, 'seed': SEED, 'cache_prompt': False, 'flash_attn': 'on',
                               'tokenizer': P('models', MODELS[m][2]), 'qwen3_enable_thinking': False if m == 'qwen3' else None,
                               'truncation_rule': '상한 도달 응답은 그대로 채점, 비율 별도 보고(㊽)',
                               'inputs': hashes, 'gpu_after_load': mem, 'load_sec': srv.load_sec,
                               'packages': package_versions(['transformers', 'torch']), 'python': sys.version.split()[0],
                               'script_sha256': file_sha256(os.path.abspath(__file__)),
                               'common_sha256': file_sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rag_common.py')),
                               'created': datetime.datetime.now().isoformat(timespec='seconds')},
                              open(meta_fp, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
                cmap = {} if k == 'cb' else {c['item_id']: c for c in ctxs[lang][k]}
                with open(fp, 'a', encoding='utf-8', newline='\n') as f:
                    for iid in todo:
                        it = items[lang][iid]
                        if k == 'cb':
                            msgs, want, ctx_id = cb_messages(cb_cfg, m, it['question'], lang), None, None
                        else:
                            c = cmap[iid]
                            block = render_docs([clauses[lang][x] for x in c['doc_order']], lang=lang)
                            msgs = build_messages(tpl, m, block, it['question'], lang=lang)
                            want = c['input_tokens_by_template'][m][tpl] if lang == 'ko' else c['input_tokens'][m]
                            ctx_id = c['context_id']
                        kw = {'enable_thinking': False} if m == 'qwen3' else {}
                        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
                        ids = tok(text, add_special_tokens=False)['input_ids']
                        if want is not None and len(ids) != want:
                            sys.exit(f'{ctx_id}: 입력 토큰 {len(ids)} ≠ 문맥 파일 기록 {want}')
                        if len(ids) + a.n_predict > a.ctx:
                            sys.exit(f'{iid} {cid}: 입력 {len(ids)} + 생성 {a.n_predict} > {a.ctx}')
                        if first:
                            check_vocab(srv, tok, ids, log_path); first = False
                        r = srv.complete(ids, a.n_predict, SEED)
                        if r.get('tokens_evaluated') != len(ids):
                            sys.exit(f'{iid}: 서버가 받은 입력 {r.get("tokens_evaluated")} ≠ 보낸 입력 {len(ids)}')
                        tm = r.get('timings', {})
                        row = {'cond_id': cid, 'item_id': iid, 'context_id': ctx_id, 'type': it['type'],
                               'output': r['content'], 'out_tokens': r.get('tokens'),
                               'n_in': len(ids), 'n_out': r.get('tokens_predicted'),
                               'hit_max_tokens': r.get('stop_type') == 'limit', 'stop_type': r.get('stop_type'),
                               'prompt_ms': tm.get('prompt_ms'), 'predicted_ms': tm.get('predicted_ms'),
                               'sec': r['_wall_sec'], 'seed': SEED, 'ts': datetime.datetime.now().isoformat(timespec='seconds')}
                        f.write(json.dumps(row, ensure_ascii=False) + '\n'); f.flush()
                        n_all += 1
                        if n_all % 25 == 0 or n_all == 1:
                            el = time.time() - t_all
                            print(f'  {cid} {iid} in={len(ids)} out={row["n_out"]} {row["sec"]}s | 누적 {n_all}/{total_todo}, '
                                  f'{el/60:.0f}분, 이 속도면 남은 {el/n_all*(total_todo-n_all)/3600:.1f}h')
                print(f'  완료 {cid}')
        finally:
            srv.stop()
    print(f'끝. {n_all}건, {(time.time()-t_all)/3600:.2f}h')

if __name__ == '__main__':
    main()
