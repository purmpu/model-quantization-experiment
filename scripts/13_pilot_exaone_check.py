# 13_pilot_exaone_check.py — 파일럿: EXAONE GGUF(F16) 대 transformers 원본 대조 (2026-10-14, 결정 ㉓·㊾)
#   ㉓: 변환 때 RMSNorm epsilon 키 이름을 보정했고, tokenizer.ggml.pre = exaone4로 기록됨 → 두 가지를 확인한다.
#   (1) 출력 일치: 템플릿 선택용 30문항(T1, 생성 때와 같은 입력 토큰)으로 transformers 원본(fp16, GPU) greedy 생성 →
#       llama.cpp F16 출력(runs\pilot\template_select의 T1)과 토큰 단위로 비교(완전 일치 수, 첫 불일치 위치).
#   (2) 토큰화 비교(참고): llama.cpp 토크나이저(/tokenize)와 HF 토크나이저가 같은 문자열을 같은 ID로 자르는지.
#       생성은 HF로 만든 ID를 직접 넣으므로(llama_runner) 결과에는 영향이 없지만, 다르면 부록에 기록한다.
#
# EXAONE 3.5의 원본 코드(trust_remote_code, 모델 폴더의 modeling_exaone.py)는 transformers 5.0~5.1용으로 생성된 코드다:
#   RopeParameters·maybe_autocast(5.x에만 있음)를 쓰면서 create_causal_mask(input_embeds=…)(5.2부터 inputs_embeds로 바뀜)를 호출한다.
#   → 5.19(ragex)와 4.57 모두 실패. 5.1.0에서 작은 무작위 EXAONE으로 generate까지 되는 것을 작업 공간에서 확인(10/14).
# 그래서 (1)의 생성만 transformers 5.1.0을 별도 폴더에 설치해 실행한다(콘다 환경 ragex는 그대로). 입력 토큰은 ragex(5.19)에서 만든다.
#
# 사용 (PC, GPU 단독, 차례대로):
#   python scripts\13_pilot_exaone_check.py --stage prompts
#   pip install --target C:\labex\tools\tf510 --no-deps transformers==5.1.0
#   set "PYTHONPATH=C:\labex\tools\tf510"
#   python scripts\13_pilot_exaone_check.py --stage hf
#   set PYTHONPATH=
#   python scripts\13_pilot_exaone_check.py --stage tokenize
import argparse, datetime, gc, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, load_clauses, render_docs, build_messages, package_versions
from llama_runner import MODELS, gguf_path, Server, fit_ngl

M = 'exaone'
TID = 'T1'

def paths(root):
    P = lambda *x: os.path.join(root, *x)
    prefix, w16, hf_dir = MODELS[M]
    out_dir = P('runs', 'pilot', 'exaone_check'); os.makedirs(out_dir, exist_ok=True)
    return P, prefix, w16, hf_dir, out_dir

def stage_prompts(a):
    """ragex(transformers 5.19)에서 생성 실험과 같은 방식으로 입력 토큰을 만든다."""
    P, prefix, w16, hf_dir, out_dir = paths(a.root)
    import transformers
    from transformers import AutoTokenizer
    items = {it['item_id']: it for it in load_jsonl(P('data', 'evalset', 'pilot30.jsonl'))}
    ctxs = load_jsonl(P('data', 'contexts', 'pilot_k10.jsonl'))
    C = load_clauses([P('data', 'corpus'), P('data', 'corpus_pilot')], [P('data', 'counterfactual', 'CF_clauses_pilot.jsonl')])
    ref = {r['item_id']: r for r in load_jsonl(P('runs', 'pilot', 'template_select', prefix, f'{prefix}__w-{w16}__kv-f16__k10__ko__{TID}.jsonl'))}
    tok = AutoTokenizer.from_pretrained(P('models', hf_dir), trust_remote_code=True)
    out = {}
    for c in ctxs:
        msgs = build_messages(TID, M, render_docs([C[i] for i in c['doc_order']]), items[c['item_id']]['question'])
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False)['input_ids']
        assert len(ids) == ref[c['item_id']]['n_in'] == c['input_tokens_by_template'][M][TID], c['context_id']
        out[c['item_id']] = {'text': text, 'ids': ids}
    json.dump({'transformers': transformers.__version__, 'template': TID, 'prompts': out},
              open(os.path.join(out_dir, 'prompts.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'입력 {len(out)}개 저장 (transformers {transformers.__version__}, 길이가 생성 때와 모두 같음)')

def stage_hf(a):
    """transformers 5.1.0(별도 폴더)으로 원본 EXAONE greedy 생성 → llama.cpp F16 출력과 비교."""
    P, prefix, w16, hf_dir, out_dir = paths(a.root)
    import torch, transformers
    if transformers.__version__ != '5.1.0':
        sys.exit(f'transformers {transformers.__version__}가 불러와짐 → PYTHONPATH=C:\\labex\\tools\\tf510 설정 후 실행')
    from transformers import AutoModelForCausalLM
    pr = json.load(open(os.path.join(out_dir, 'prompts.json'), encoding='utf-8'))['prompts']
    ref = {r['item_id']: r for r in load_jsonl(P('runs', 'pilot', 'template_select', prefix, f'{prefix}__w-{w16}__kv-f16__k10__ko__{TID}.jsonl'))}
    out_fp = os.path.join(out_dir, 'hf_vs_gguf.jsonl')
    done = {json.loads(l)['item_id'] for l in open(out_fp, encoding='utf-8')} if os.path.exists(out_fp) else set()
    # accelerate 없이: CPU에 fp16으로 불러온 뒤 GPU로 옮긴다 (RAM 약 5GB 사용)
    model = AutoModelForCausalLM.from_pretrained(P('models', hf_dir), trust_remote_code=True, dtype=torch.float16).to('cuda')
    model.eval()
    g = model.generation_config.eos_token_id
    eos = set(g) if isinstance(g, (list, tuple)) else {g}
    eos.discard(None)
    with open(out_fp, 'a', encoding='utf-8') as f:
        for iid, p in pr.items():
            if iid in done:
                continue
            ids = p['ids']
            with torch.no_grad():
                y = model.generate(torch.tensor([ids], device='cuda'), attention_mask=torch.ones(1, len(ids), dtype=torch.long, device='cuda'),
                                   max_new_tokens=a.n_predict, do_sample=False, num_beams=1)
            hf = y[0, len(ids):].tolist()
            while hf and hf[-1] in eos:
                hf.pop()
            gg = list(ref[iid]['out_tokens'] or [])
            while gg and gg[-1] in eos:
                gg.pop()
            k = 0
            while k < min(len(hf), len(gg)) and hf[k] == gg[k]:
                k += 1
            row = {'item_id': iid, 'n_in': len(ids), 'hf_n_out': len(hf), 'gguf_n_out': len(gg), 'exact_match': hf == gg,
                   'common_prefix': k, 'hf_out_tokens': hf, 'gguf_output': ref[iid]['output']}
            f.write(json.dumps(row, ensure_ascii=False) + '\n'); f.flush()
            print(f'{iid}: 일치={row["exact_match"]} 공통 앞부분 {k}/{max(len(hf), len(gg))}')
    json.dump({'transformers': transformers.__version__, 'torch': torch.__version__, 'dtype': 'float16'},
              open(os.path.join(out_dir, 'hf_env.json'), 'w', encoding='utf-8'), indent=2)

def stage_tokenize(a):
    """ragex에서: llama.cpp 토크나이저 비교 + 요약."""
    P, prefix, w16, hf_dir, out_dir = paths(a.root)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P('models', hf_dir), trust_remote_code=True)
    pr = json.load(open(os.path.join(out_dir, 'prompts.json'), encoding='utf-8'))['prompts']
    rows = load_jsonl(os.path.join(out_dir, 'hf_vs_gguf.jsonl'))
    assert len(rows) == len(pr), 'hf 단계가 끝나지 않았다'
    for r in rows:   # 원본 출력 문자열(디코딩은 ragex의 토크나이저로)
        r['hf_output'] = tok.decode(r['hf_out_tokens'], skip_special_tokens=True)
    gguf = gguf_path(P('models'), M, w16)
    log_path = P('logs', f'{datetime.date.today():%Y%m%d}_13_pilot_exaone_check.log')
    ngl_args, _ = fit_ngl(gguf, 8192, 'f16', log_path)
    srv = Server(gguf, 8192, 'f16', a.port, log_path, ngl_args, 20261012)
    tok_rows = []
    try:
        for iid, p in pr.items():
            lc = srv._post('/tokenize', {'content': p['text'], 'add_special': False, 'parse_special': True})['tokens']
            ids = p['ids']; k = 0
            while k < min(len(lc), len(ids)) and lc[k] == ids[k]:
                k += 1
            tok_rows.append({'item_id': iid, 'hf_len': len(ids), 'llamacpp_len': len(lc), 'same': lc == ids,
                             'first_diff': None if lc == ids else k, 'context': None if lc == ids else tok.decode(ids[max(0, k - 5): k + 5])})
    finally:
        srv.stop()
    hf_env = json.load(open(os.path.join(out_dir, 'hf_env.json'), encoding='utf-8'))
    summary = {'stage': 'pilot/exaone_check', 'decisions': ['㉓', '㊾'], 'template': TID, 'gguf': os.path.basename(gguf),
               'hf_env': hf_env, 'n': len(rows), 'exact_match': sum(r['exact_match'] for r in rows),
               'mean_common_prefix_ratio': sum(r['common_prefix'] / max(1, max(r['hf_n_out'], r['gguf_n_out'])) for r in rows) / len(rows),
               'first_divergence': [{'item_id': r['item_id'], 'common_prefix': r['common_prefix'], 'hf_n_out': r['hf_n_out'], 'gguf_n_out': r['gguf_n_out'],
                                     'hf_output': r['hf_output'], 'gguf_output': r['gguf_output']} for r in rows if not r['exact_match']],
               'tokenize_same': sum(t['same'] for t in tok_rows), 'tokenize_rows': tok_rows,
               'packages_ragex': package_versions(['transformers', 'torch']), 'created': datetime.datetime.now().isoformat(timespec='seconds')}
    json.dump(summary, open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'출력 완전 일치 {summary["exact_match"]}/{len(rows)}, 토큰화 일치 {summary["tokenize_same"]}/{len(tok_rows)} → {out_dir}\\summary.json')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--stage', required=True, choices=['prompts', 'hf', 'tokenize'])
    ap.add_argument('--n-predict', type=int, default=1024)
    ap.add_argument('--port', type=int, default=8090)
    a = ap.parse_args()
    {'prompts': stage_prompts, 'hf': stage_hf, 'tokenize': stage_tokenize}[a.stage](a)

if __name__ == '__main__':
    main()
