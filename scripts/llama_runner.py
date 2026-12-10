# llama_runner.py — llama-server를 띄우고 토큰 ID로 생성하는 공통 코드 (2026-10-14)
# 파일럿(10_*)과 본 실험(20_generate.py)이 같이 쓴다.
#
# 원칙
#  - 채팅 템플릿은 Python(HF 토크나이저, rag_common.build_messages)에서 적용하고, 토큰 ID 배열을 /completion에 보낸다.
#    llama-server는 토큰 배열 입력에 BOS를 덧붙이지 않는다(tools/server/server-common.cpp tokenize_mixed, 커밋 23b0202).
#    → 08_build_contexts.py가 센 input_tokens와 실제 입력이 같다. EXAONE의 GGUF 사전 토큰화(pre=exaone4, ㉓) 문제도 입력 쪽에서는 피한다.
#  - 시작할 때 /detokenize로 GGUF 어휘와 HF 어휘의 ID→문자열이 같은지 확인한다(다르면 중단).
#  - 온도 0(greedy), top_k 1, 시드 고정, cache_prompt 끔, 슬롯 1개.
#  - -ngl은 llama-fit-params로 정하고(여유 1GiB 기본값), 서버는 --fit off + 명시한 -ngl로 띄워 기록한다.
import json, os, subprocess, sys, time, urllib.request, urllib.error, re

LLAMA_BIN = r'C:\labex\llama.cpp\build\bin\Release'
MODELS = {   # key: (조건 ID 접두어, 16bit GGUF 이름의 형식, HF 원본 폴더)
    'qwen3':  ('qwen3-4b',       'BF16', 'Qwen3-4B'),
    'exaone': ('exaone3.5-2.4b', 'F16',  'EXAONE-3.5-2.4B'),
    'gemma3': ('gemma3-4b-it',   'BF16', 'gemma-3-4b-it'),
}

def gguf_path(models_dir, key, weight):
    return os.path.join(models_dir, 'gguf', f'{MODELS[key][0]}-{weight}.gguf')

def cond_id(key, weight, kv, k, lang):
    return f'{MODELS[key][0]}__w-{weight}__kv-{kv}__k{k}__{lang}'

def llama_commit(root=r'C:\labex'):
    p = os.path.join(root, 'llama_cpp_commit.txt')
    raw = open(p, 'rb').read()
    for enc in ('utf-16', 'utf-8-sig', 'utf-8'):
        try:
            t = raw.decode(enc)
            m = re.search(r'[0-9a-f]{40}', t.replace(' ', '').replace('\x00', ''))
            if m:
                return m.group(0)
        except UnicodeDecodeError:
            pass
    return None

def gpu_memory():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        used, total = (int(x) for x in out.split(','))
        return {'used_mib': used, 'total_mib': total}
    except Exception as e:
        return {'error': str(e)}

def base_args(gguf, ctx, kv):
    return ['-m', gguf, '-c', str(ctx), '-fa', 'on', '-ctk', kv, '-ctv', kv, '-np', '1']

def fit_ngl(gguf, ctx, kv, log_path):
    """llama-fit-params가 내놓는 '-c N -ngl N [-ot ...]'를 그대로 받아 인자 목록으로 돌려준다."""
    exe = os.path.join(LLAMA_BIN, 'llama-fit-params.exe')
    r = subprocess.run([exe] + base_args(gguf, ctx, kv), capture_output=True, text=True, timeout=600)
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write('### llama-fit-params\n' + r.stdout + '\n--- stderr ---\n' + r.stderr + '\n')
    line = next((l for l in r.stdout.splitlines() if '-ngl' in l), None)
    if r.returncode != 0 or line is None:
        sys.exit(f'llama-fit-params 실패 (로그: {log_path})')
    m = re.search(r'-c\s+(\d+)', line)
    if m and int(m.group(1)) != ctx:
        sys.exit(f'llama-fit-params가 문맥 길이를 {m.group(1)}로 줄이려 함 → 8K가 들어가지 않는다. 로그: {log_path}')
    import shlex
    toks = shlex.split(line, posix=False)
    extra = []
    i = 0
    while i < len(toks):
        if toks[i] in ('-ngl', '-ts', '-ot'):
            extra += [toks[i], toks[i + 1].strip('"')]
            i += 2
        else:
            i += 1
    return extra, line.strip()

class Server:
    def __init__(self, gguf, ctx, kv, port, log_path, ngl_args, seed):
        self.url = f'http://127.0.0.1:{port}'
        exe = os.path.join(LLAMA_BIN, 'llama-server.exe')
        self.cmd = ([exe] + base_args(gguf, ctx, kv) + ngl_args +
                    ['--fit', 'off', '--seed', str(seed), '--host', '127.0.0.1', '--port', str(port), '--no-webui'])
        self.log = open(log_path, 'a', encoding='utf-8')
        self.log.write('### llama-server\n' + subprocess.list2cmdline(self.cmd) + '\n')
        self.log.flush()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, creationflags=flags)
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                sys.exit(f'llama-server가 시작 중 종료됨(메모리 부족 등). 로그: {log_path}')
            try:
                with urllib.request.urlopen(self.url + '/health', timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if time.time() - t0 > 900:
                self.stop()
                sys.exit('llama-server 로드 시간 초과(15분)')
            time.sleep(2)
        self.load_sec = round(time.time() - t0, 1)

    def _post(self, path, body, timeout=900):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))

    def detokenize(self, ids):
        return self._post('/detokenize', {'tokens': ids})['content']

    def complete(self, ids, n_predict, seed):
        body = {'prompt': ids, 'n_predict': n_predict, 'temperature': 0.0, 'top_k': 1, 'seed': seed,
                'cache_prompt': False, 'return_tokens': True, 'stream': False}
        t0 = time.time()
        r = self._post('/completion', body)
        r['_wall_sec'] = round(time.time() - t0, 3)
        return r

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()

def check_vocab(server, tok, ids, log_path):
    """GGUF 어휘(llama.cpp)와 HF 어휘가 같은 ID를 같은 문자열로 읽는지 확인."""
    a = server.detokenize(ids)
    b = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if a != b:
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write('### 어휘 불일치\n--- llama.cpp ---\n' + a + '\n--- HF ---\n' + b + '\n')
        server.stop()
        sys.exit(f'GGUF와 HF 토크나이저의 ID→문자열이 다르다. 로그 {log_path}를 Claude에 공유할 것')
