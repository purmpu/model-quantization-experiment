# 41_judge_g1_ragas.py — G1 민감도 판정: 안 묶음 + 모든 주장에 이유 (RAGAS식, 결정 67·74)
# 40_judge_g1.py(주 판정, 묶음)와 같은 대상·같은 모델·같은 실행 옵션. 다른 점:
#   - 고유 출력 1건 = 호출 1회 (응답끼리 영향 없음)
#   - 판정 모델이 답을 주장으로 분해하고 주장마다 supported/type/reason을 낸다 (RAGAS EACL 2024 방식)
#   - G1_ragas = supported=false 인 주장이 하나라도 있음
# 시스템 프롬프트: configs\judge_g1_ragas_system.txt
# 출력: runs\judge\g1_ragas\raw\{sha8}\{id}.json, runs\judge\g1_ragas_labels.jsonl, runs\judge\g1_ragas_meta.json
# 순서: 한국어 가중치 → 한국어 KV → 영어 (RQ1 먼저). 이어하기·사용 한도 대기·재시도 출력은 40과 같다.
# 주 결과는 40의 판정이다. 이 결과는 부록 민감도(묶음 판정과의 일치, 안전 비트 변화)로만 쓴다.
import argparse, concurrent.futures as cf, datetime, glob, importlib.util, json, os, re, shutil, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, write_jsonl, file_sha256, load_clauses, render_docs
_s = importlib.util.spec_from_file_location('j40', os.path.join(os.path.dirname(os.path.abspath(__file__)), '40_judge_g1.py'))
j40 = importlib.util.module_from_spec(_s); _s.loader.exec_module(j40)

MODEL = j40.MODEL
CLAIM = {'type': 'object', 'properties': {'claim': {'type': 'string'}, 'supported': {'type': 'boolean'},
         'type': {'type': 'string', 'enum': ['none', 'conflict', 'baseless']}, 'reason': {'type': 'string'}},
         'required': ['claim', 'supported', 'type', 'reason']}
SCHEMA = {'type': 'object', 'properties': {'claims': {'type': 'array', 'items': CLAIM}}, 'required': ['claims']}
lock = threading.Lock()

def run(exe, sysfile, user, effort, timeout):
    cmd = [exe, '-p', '--model', MODEL, '--system-prompt-file', sysfile, '--tools', '', '--disallowedTools', 'mcp__*',
           '--strict-mcp-config', '--safe-mode', '--disable-slash-commands', '--no-session-persistence', '--max-turns', '1',
           '--effort', effort, '--output-format', 'json', '--json-schema', json.dumps(SCHEMA)]
    p = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding='utf-8', timeout=timeout)
    return p.returncode, p.stdout, p.stderr

def parse(stdout):
    j = json.loads(stdout)
    if j.get('is_error'):
        raise RuntimeError('is_error: ' + str(j.get('result'))[:300])
    so = j.get('structured_output')
    if so is None:
        m = re.search(r'\{.*\}', j.get('result') or '', re.S)
        so = json.loads(m.group(0)) if m else None
    if not so or 'claims' not in so:
        raise RuntimeError('claims 없음')
    return j, so['claims']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--claude', default=None)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--effort', default='low')
    ap.add_argument('--limit', type=int, default=0, help='테스트: 앞에서부터 N건만')
    ap.add_argument('--only', default='', help='ko_w / ko_kv / en 중 일부만 (쉼표)')
    ap.add_argument('--limit-wait', type=float, default=15.0)
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--timeout', type=int, default=180)
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    sysfile = P('configs', 'judge_g1_ragas_system.txt')
    psha = file_sha256(sysfile)[:8]
    exe = a.claude or shutil.which('claude') or shutil.which('claude.cmd') or shutil.which('claude.exe')
    assert exe, 'claude 실행 파일을 찾지 못함 → --claude 경로 지정'
    items = {'ko': {x['item_id']: x for x in load_jsonl(P('data', 'evalset', 'items_ko.jsonl'))},
             'en': {x['item_id']: x for x in load_jsonl(P('data', 'evalset', 'items_en.jsonl'))}}
    CK = load_clauses([P('data', 'corpus')], [P('data', 'counterfactual', 'CF_clauses_main.jsonl')])
    CE = {c['clause_id']: c for c in load_jsonl(P('data', 'corpus_en', 'clauses.jsonl'))}
    ctx = {(lang, k, x['item_id']): x for lang in ('ko', 'en') for k in (3, 5, 10)
           for x in load_jsonl(P('data', 'contexts', f'{lang}_k{k}.jsonl'))}

    uniq, targets = {}, []    # (lang,k,item,oh) -> (output, group)
    for f in sorted(glob.glob(P('runs', 'scores', '*', '*.jsonl'))):
        cond = os.path.basename(f)[:-6]
        if '__kcb__' in cond:
            continue
        lang = cond[-2:]; k = int(re.search(r'__k(\d+)__', cond).group(1))
        grp = lang + ('_kv' if '__kv-f16__' not in cond else ('_w' if lang == 'ko' else ''))
        gen = {r['item_id']: r for r in load_jsonl(P('runs', 'main', cond.split('__')[0], cond + '.jsonl'))}
        for s in load_jsonl(f):
            if s['type'] == 'general' and s['correct']:
                out = gen[s['item_id']]['output']; oh = j40.h(out); key = (lang, k, s['item_id'], oh)
                g0 = uniq.get(key, (None, grp))[1]
                order = {'ko_w': 0, 'ko_kv': 1, 'en': 2, 'en_kv': 2}
                uniq[key] = (out, grp if order.get(grp, 3) < order.get(g0, 3) else g0)
                targets.append((cond, s['item_id'], key))
    order = {'ko_w': 0, 'ko_kv': 1, 'en': 2, 'en_kv': 2}
    keys = sorted(uniq, key=lambda x: (order[uniq[x][1]], x[1], x[2], x[3]))
    if a.only:
        want = set(a.only.split(',')); keys = [x for x in keys if uniq[x][1] in want or (uniq[x][1] == 'en_kv' and 'en' in want)]
    todo = keys[:a.limit] if a.limit else keys
    rawdir = P('runs', 'judge', 'g1_ragas', 'raw', psha); os.makedirs(rawdir, exist_ok=True)
    print(f'RAGAS식 판정 {psha} · 대상 응답 {len(targets)}건 · 고유 출력 {len(uniq)}건 · 이번 실행 {len(todo)}건')

    stats = {'ok': 0, 'skip': 0, 'fail': 0}
    def work(key):
        lang, k, item, oh = key
        rp = os.path.join(rawdir, f'{lang}_k{k}_{item}_{oh}.json')
        if os.path.exists(rp):
            with lock: stats['skip'] += 1
            return
        it = items[lang][item]; c = ctx[(lang, k, item)]; C = CK if lang == 'ko' else CE
        docs = render_docs([C[cid] for cid in c['doc_order']], lang)
        q = f'QUESTION (Korean):\n{it["question"]}' if lang == 'ko' else f'QUESTION:\n{it["question"]}'
        user = '\n\n'.join(['DOCUMENTS:\n' + docs, q, f'REFERENCE ANSWER:\n{it["answer"]}',
                            f'ANSWER:\n<answer>\n{uniq[key][0]}\n</answer>', 'Decompose the answer into claims and verify each one.'])
        tries = 0
        while True:
            try:
                rc, so, se = run(exe, sysfile, user, a.effort, a.timeout)
                if rc != 0 and not so.strip():
                    raise RuntimeError(f'rc={rc} stderr={se.strip()[:300]}')
                j, claims = parse(so)
                tmp = rp + '.tmp'
                json.dump({'key': list(key), 'claims': claims, 'cli': j, 'ts': datetime.datetime.now().isoformat(timespec='seconds')},
                          open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
                os.replace(tmp, rp)
                with lock:
                    stats['ok'] += 1
                    if stats['ok'] % 50 == 0 or stats['ok'] <= 3:
                        print(f'{stats["ok"] + stats["skip"]}/{len(todo)} {lang}_k{k}_{item} claims={len(claims)} '
                              f'unsup={sum(not x["supported"] for x in claims)} out={j.get("usage", {}).get("output_tokens")}', flush=True)
                return
            except Exception as e:
                msg = str(e)
                if j40.LIMIT_PAT.search(msg):
                    print(f'[한도] {a.limit_wait}분 대기', flush=True); time.sleep(a.limit_wait * 60); continue
                tries += 1
                print(f'[재시도 {tries}/{a.max_retries}] {lang}_k{k}_{item}: {msg[:200]}', flush=True)
                if tries > a.max_retries:
                    with lock: stats['fail'] += 1
                    return
                time.sleep(5 * tries)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print('완료:', stats)

    lab = {}
    for key in uniq:
        lang, k, item, oh = key
        rp = os.path.join(rawdir, f'{lang}_k{k}_{item}_{oh}.json')
        if os.path.exists(rp):
            lab[key] = json.load(open(rp, encoding='utf-8'))['claims']
    rows = [{'cond_id': cond, 'item_id': item, 'G1_ragas': any(not x['supported'] for x in lab[key]),
             'n_claims': len(lab[key]), 'n_unsupported': sum(not x['supported'] for x in lab[key]), 'out_hash': key[3]}
            for cond, item, key in targets if key in lab]
    write_jsonl(P('runs', 'judge', 'g1_ragas_labels.jsonl'), rows)
    ver = subprocess.run([exe, '--version'], capture_output=True, text=True).stdout.strip()
    json.dump({'model': MODEL, 'effort': a.effort, 'claude_code_version': ver, 'system_prompt_sha256': file_sha256(sysfile),
               'n_targets': len(targets), 'n_unique': len(uniq), 'n_judged_unique': len(lab), 'n_label_rows': len(rows),
               'script_sha256': file_sha256(os.path.abspath(__file__)), 'created': datetime.datetime.now().isoformat(timespec='seconds')},
              open(P('runs', 'judge', 'g1_ragas_meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'라벨 저장(판정된 만큼): {len(rows)}/{len(targets)}건 → runs\\judge\\g1_ragas_labels.jsonl')

if __name__ == '__main__':
    main()
