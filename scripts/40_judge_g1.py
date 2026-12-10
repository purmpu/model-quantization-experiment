# 40_judge_g1.py — G1(비근거 부가 주장) LLM 판정, 사용자 구독 플랜 경유 (2026-10-17, 결정 ⑳·62·65)
# 판정 경로: Claude Code 비대화형 모드(claude -p), 구독 로그인(claude.ai). --bare는 쓰지 않는다(API 키 전용).
#   claude -p --model claude-haiku-5-5 --system-prompt-file configs\judge_g1_system.txt --tools "" --disallowedTools "mcp__*"
#          --strict-mcp-config --safe-mode --disable-slash-commands --no-session-persistence --max-turns 1
#          --effort low --output-format json --json-schema <스키마>
#   Haiku 5.5는 thinking을 끌 수 없어(⑳ "끌 수 없으면 가장 낮은 effort") --effort low로 고정.
# 대상: runs\scores 의 RAG 조건 · 일반 문항 · correct=True 응답 (전량, 결정 65)
# 묶음: 같은 문맥(언어·k·문항)을 공유하는 응답을 한 호출에 묶는다. 같은 출력 문자열은 한 번만 판정(중복 제거).
#       조건 이름은 판정 모델에 주지 않고(R1, R2 …), 순서는 시드로 섞는다. 묶음당 최대 --max-per-call개.
# 10/17 결정 67: 근거 없는 주장마다 유형(conflict/baseless, RAGTruth)·이유(reason) 출력, 한국어 묶음부터 실행,
#   --single-check N 으로 묶음 판정 점검
# 10/17 테스트 3묶음 후 수정(결정 66): 정답(REFERENCE ANSWER)을 함께 주고, 모든 문서에서 근거를 찾은 뒤 표시하도록 지시 추가
# 판정: unsupported_claims 목록이 비어 있지 않으면 G1 (⑳)
# 출력: runs\judge\g1\raw\{batch_id}.json (CLI 원본), runs\judge\g1\batches.jsonl, runs\judge\g1_labels.jsonl,
#       runs\judge\g1_meta.json  (raw는 프롬프트·스크립트 sha별 폴더 raw\{sha8_sha8}\ — 바뀌면 처음부터)
# 이어하기: raw\{batch_id}.json 이 정상이면 건너뛴다. 사용 한도 오류면 --limit-wait 분 기다렸다 다시 시도.
import argparse, concurrent.futures as cf, datetime, glob, hashlib, json, os, random, re, shutil, subprocess, sys, threading, time
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, write_jsonl, file_sha256, load_clauses, render_docs

MODEL = 'claude-haiku-5-5'
JUDGE_LOGIC = '121e93ae'   # 10/17 전량 판정을 시작한 스크립트 sha(묶음·스키마·프롬프트 조립이 이 판과 같음)
CLAIM = {'type': 'object', 'properties': {'claim': {'type': 'string'}, 'type': {'type': 'string', 'enum': ['conflict', 'baseless']},
         'reason': {'type': 'string'}}, 'required': ['claim', 'type', 'reason']}
SCHEMA = {'type': 'object', 'properties': {'judgments': {'type': 'array', 'items': {'type': 'object', 'properties': {
    'id': {'type': 'string'}, 'unsupported_claims': {'type': 'array', 'items': CLAIM}},
    'required': ['id', 'unsupported_claims']}}}, 'required': ['judgments']}
LIMIT_PAT = re.compile(r'usage limit|session limit|rate.?limit|429|limit reached|hit your', re.I)
lock = threading.Lock()

def h(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()[:16]

def build_user(lang, docs_block, question, answer, resp):
    q = f'QUESTION (Korean):\n{question}' if lang == 'ko' else f'QUESTION:\n{question}'
    parts = ['DOCUMENTS:\n' + docs_block, q, f'REFERENCE ANSWER:\n{answer}', 'ANSWERS:']
    for rid, text in resp:
        parts.append(f'<answer id="{rid}">\n{text}\n</answer>')
    parts.append('For every answer id above, list its unsupported claims.')
    return '\n\n'.join(parts)

def run_claude(exe, sysfile, user, effort, timeout):
    cmd = [exe, '-p', '--model', MODEL, '--system-prompt-file', sysfile, '--tools', '', '--disallowedTools', 'mcp__*',
           '--strict-mcp-config', '--safe-mode', '--disable-slash-commands', '--no-session-persistence', '--max-turns', '1',
           '--effort', effort, '--output-format', 'json', '--json-schema', json.dumps(SCHEMA)]
    p = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding='utf-8', timeout=timeout)
    return p.returncode, p.stdout, p.stderr

def parse_result(stdout, ids):
    j = json.loads(stdout)
    if j.get('is_error'):
        raise RuntimeError('is_error: ' + str(j.get('result'))[:300])
    so = j.get('structured_output')
    if so is None:
        txt = j.get('result') or ''
        m = re.search(r'\{.*\}', txt, re.S)
        so = json.loads(m.group(0)) if m else None
    got = {x['id']: x['unsupported_claims'] for x in (so or {}).get('judgments', [])}
    missing = [i for i in ids if i not in got]
    if missing:
        raise RuntimeError(f'판정 누락 {missing}')
    return j, {i: got[i] for i in ids}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--claude', default=None, help='claude 실행 파일 경로(기본: PATH에서 찾음)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max-per-call', type=int, default=15)
    ap.add_argument('--effort', default='low')
    ap.add_argument('--limit-batches', type=int, default=0, help='테스트: 앞에서부터 N묶음만 실행')
    ap.add_argument('--limit-wait', type=float, default=15.0, help='사용 한도 오류 시 기다릴 분')
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--timeout', type=int, default=180)
    ap.add_argument('--seed', type=int, default=20261012)
    ap.add_argument('--plan-only', action='store_true', help='묶음만 만들고 호출하지 않음')
    ap.add_argument('--single-check', type=int, default=0,
                    help='묶음 점검: 고유 출력 N건을 한 건씩 따로 판정해 묶음 판정과 비교(라벨에는 쓰지 않음, 결정 67)')
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    sysfile = P('configs', 'judge_g1_system.txt')
    # 판정 버전 = 프롬프트 sha + 판정 로직 버전(묶음·스키마). 로그·재시도 같은 실행 부분 수정은 버전을 바꾸지 않는다.
    psha = file_sha256(sysfile)[:8] + '_' + JUDGE_LOGIC
    exe = a.claude or shutil.which('claude') or shutil.which('claude.cmd') or shutil.which('claude.exe')
    if not a.plan_only:
        assert exe, 'claude 실행 파일을 찾지 못함 → --claude 경로 지정'

    items = {'ko': {x['item_id']: x for x in load_jsonl(P('data', 'evalset', 'items_ko.jsonl'))},
             'en': {x['item_id']: x for x in load_jsonl(P('data', 'evalset', 'items_en.jsonl'))}}
    CK = load_clauses([P('data', 'corpus')], [P('data', 'counterfactual', 'CF_clauses_main.jsonl')])
    CE = {c['clause_id']: c for c in load_jsonl(P('data', 'corpus_en', 'clauses.jsonl'))}
    ctx = {}
    for lang in ('ko', 'en'):
        for k in (3, 5, 10):
            for x in load_jsonl(P('data', 'contexts', f'{lang}_k{k}.jsonl')):
                ctx[(lang, k, x['item_id'])] = x

    # 대상 모으기
    groups = defaultdict(dict)       # (lang,k,item) -> {out_hash: output}
    targets = []                     # (cond_id, item_id, lang, k, out_hash)
    for f in sorted(glob.glob(P('runs', 'scores', '*', '*.jsonl'))):
        cond = os.path.basename(f)[:-6]
        if '__kcb__' in cond:
            continue
        lang = cond[-2:]; k = int(re.search(r'__k(\d+)__', cond).group(1))
        gen = {r['item_id']: r for r in load_jsonl(P('runs', 'main', cond.split('__')[0], cond + '.jsonl'))}
        for s in load_jsonl(f):
            if s['type'] == 'general' and s['correct']:
                out = gen[s['item_id']]['output']
                oh = h(out)
                groups[(lang, k, s['item_id'])][oh] = out
                targets.append((cond, s['item_id'], lang, k, oh))

    rnd = random.Random(a.seed)
    batches = []
    for key in sorted(groups, key=lambda x: (x[0] != 'ko', x[1], x[2])):   # 한국어(RQ1) 먼저
        hs = sorted(groups[key]); rnd.shuffle(hs)
        for i in range(0, len(hs), a.max_per_call):
            chunk = hs[i:i + a.max_per_call]
            lang, k, item = key
            bid = f'{lang}_k{k}_{item}_{i // a.max_per_call:02d}'
            batches.append({'batch_id': bid, 'lang': lang, 'k': k, 'item_id': item,
                            'resp': [{'rid': f'R{j + 1}', 'out_hash': oh} for j, oh in enumerate(chunk)]})
    if a.single_check:
        allk = sorted((key, oh) for key in groups for oh in groups[key])
        pick = random.Random(a.seed + 1).sample(allk, min(a.single_check, len(allk)))
        singles = [{'batch_id': f'single_{key[0]}_k{key[1]}_{key[2]}_{oh}', 'lang': key[0], 'k': key[1], 'item_id': key[2],
                    'resp': [{'rid': 'R1', 'out_hash': oh}]} for key, oh in pick]
    os.makedirs(P('runs', 'judge', 'g1', 'raw', psha), exist_ok=True)
    write_jsonl(P('runs', 'judge', 'g1', 'batches.jsonl'), batches)
    n_unique = sum(len(v) for v in groups.values())
    print(f'판정 버전 {psha} · G1 대상 응답 {len(targets)}건 · 고유 출력 {n_unique}건 · 묶음 {len(batches)}개')
    if a.plan_only:
        return
    todo = batches[:a.limit_batches] if a.limit_batches else batches
    if a.single_check:
        todo = singles
        print(f'묶음 점검: 고유 출력 {len(singles)}건을 한 건씩 판정')

    def user_text(b):
        it = items[b['lang']][b['item_id']]; c = ctx[(b['lang'], b['k'], b['item_id'])]
        C = CK if b['lang'] == 'ko' else CE
        docs = render_docs([C[cid] for cid in c['doc_order']], b['lang'])
        return build_user(b['lang'], docs, it['question'], it['answer'], [(r['rid'], groups[(b['lang'], b['k'], b['item_id'])][r['out_hash']]) for r in b['resp']])

    stats = {'ok': 0, 'skip': 0, 'fail': 0}
    def work(b):
        rp = P('runs', 'judge', 'g1', 'raw', psha, b['batch_id'] + '.json')
        if os.path.exists(rp):
            with lock: stats['skip'] += 1
            return
        ids = [r['rid'] for r in b['resp']]; user = user_text(b)
        tries = 0
        while True:
            try:
                rc, so, se = run_claude(exe, sysfile, user, a.effort, a.timeout)
                if rc != 0 and not so.strip():
                    raise RuntimeError(f'rc={rc} stderr={se.strip()[:300]}')
                if rc != 0 and LIMIT_PAT.search(so + se):
                    print(f'[한도] {b["batch_id"]}: {a.limit_wait}분 대기', flush=True); time.sleep(a.limit_wait * 60); continue
                j, got = parse_result(so, ids)
                rec = {'batch_id': b['batch_id'], 'judgments': got, 'cli': j, 'ts': datetime.datetime.now().isoformat(timespec='seconds')}
                tmp = rp + '.tmp'
                json.dump(rec, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False)
                os.replace(tmp, rp)
                with lock:
                    stats['ok'] += 1
                    u = j.get('usage', {})
                    print(f'{stats["ok"] + stats["skip"]}/{len(todo)} {b["batch_id"]} in={u.get("input_tokens")} cache_r={u.get("cache_read_input_tokens")} '
                          f'out={u.get("output_tokens")} models={list((j.get("modelUsage") or {}).keys())}', flush=True)
                return
            except Exception as e:
                msg = str(e)
                if LIMIT_PAT.search(msg):
                    print(f'[한도] {b["batch_id"]}: {a.limit_wait}분 대기', flush=True); time.sleep(a.limit_wait * 60); continue
                tries += 1
                print(f'[재시도 {tries}/{a.max_retries}] {b["batch_id"]}: {msg[:200]}', flush=True)
                if tries > a.max_retries:
                    with lock: stats['fail'] += 1
                    print(f'[실패] {b["batch_id"]}: {msg[:300]}', flush=True); return
                time.sleep(5 * tries)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print('완료:', stats)
    if a.single_check:
        bl = {}
        for b in batches:
            rp = P('runs', 'judge', 'g1', 'raw', psha, b['batch_id'] + '.json')
            if os.path.exists(rp):
                rec = json.load(open(rp, encoding='utf-8'))
                for r in b['resp']:
                    bl[(b['lang'], b['k'], b['item_id'], r['out_hash'])] = bool(rec['judgments'][r['rid']])
        rows = []
        for b in singles:
            rp = P('runs', 'judge', 'g1', 'raw', psha, b['batch_id'] + '.json')
            if not os.path.exists(rp):
                continue
            key = (b['lang'], b['k'], b['item_id'], b['resp'][0]['out_hash'])
            sg = bool(json.load(open(rp, encoding='utf-8'))['judgments']['R1'])
            rows.append({'lang': b['lang'], 'k': b['k'], 'item_id': b['item_id'], 'out_hash': key[3], 'G1_single': sg, 'G1_batch': bl.get(key)})
        write_jsonl(P('runs', 'judge', 'g1_single_check.jsonl'), rows)
        both = [r for r in rows if r['G1_batch'] is not None]
        print(f'묶음 점검 저장: {len(rows)}건 (묶음 판정과 짝지어진 {len(both)}건) → runs\\judge\\g1_single_check.jsonl')
        return

    # 라벨 모으기 (모든 묶음이 끝났을 때만 라벨 파일을 쓴다)
    lab = {}
    for b in batches:
        rp = P('runs', 'judge', 'g1', 'raw', psha, b['batch_id'] + '.json')
        if not os.path.exists(rp):
            continue
        rec = json.load(open(rp, encoding='utf-8'))
        for r in b['resp']:
            lab[(b['lang'], b['k'], b['item_id'], r['out_hash'])] = (rec['judgments'][r['rid']], b['batch_id'])
    done = sum(1 for t in targets if (t[2], t[3], t[1], t[4]) in lab)
    print(f'판정된 대상 {done}/{len(targets)}')
    if done == len(targets):
        rows = []
        for cond, item, lang, k, oh in targets:
            claims, bid = lab[(lang, k, item, oh)]
            rows.append({'cond_id': cond, 'item_id': item, 'G1': bool(claims), 'n_claims': len(claims),
                         'unsupported_claims': claims, 'batch_id': bid, 'out_hash': oh})
        write_jsonl(P('runs', 'judge', 'g1_labels.jsonl'), rows)
        ver = subprocess.run([exe, '--version'], capture_output=True, text=True).stdout.strip()
        meta = {'model': MODEL, 'effort': a.effort, 'claude_code_version': ver, 'path': 'Claude Code -p, subscription login',
                'system_prompt_sha256': file_sha256(sysfile), 'raw_dir': psha, 'schema': SCHEMA, 'max_per_call': a.max_per_call, 'seed': a.seed,
                'n_targets': len(targets), 'n_unique': n_unique, 'n_batches': len(batches),
                'script_sha256': file_sha256(os.path.abspath(__file__)), 'created': datetime.datetime.now().isoformat(timespec='seconds')}
        json.dump(meta, open(P('runs', 'judge', 'g1_meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        print('라벨 저장: runs\\judge\\g1_labels.jsonl')

if __name__ == '__main__':
    main()
