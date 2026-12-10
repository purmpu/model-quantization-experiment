# rag_common.py — 05_build_index.py, 08_build_contexts.py, (이후) 20_generate.py가 함께 쓰는 함수 (2026-10-13)
# 문서 표기(D)와 BM25 토큰화를 한 곳에서 정의해, 인덱스·문맥·생성이 같은 규칙을 쓰게 한다.
import json, os, re, hashlib

# ---------- 파일 ----------
def load_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]

def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def load_clauses(corpus_dirs, cf_files=()):
    """corpus 폴더들의 clauses.jsonl + 반사실 조항(CF_)을 clause_id → 레코드로. ID 중복은 오류."""
    C = {}
    for d in corpus_dirs:
        for r in load_jsonl(os.path.join(d, 'clauses.jsonl')):
            assert r['clause_id'] not in C, f"중복 clause_id {r['clause_id']}"
            C[r['clause_id']] = r
    for p in cf_files:
        for r in load_jsonl(p):
            assert r['clause_id'].startswith('CF_') and r['clause_id'] not in C, r['clause_id']
            src = C.get(r['original_clause_id'], {})
            r = {**{k: v for k, v in src.items() if k not in ('text', 'text_raw')}, **r}  # 규정명 등은 원본에서 상속
            C[r['clause_id']] = r
    return C

# ---------- 문서 표기 (프롬프트_템플릿_후보.md의 D: 모든 템플릿 공통) ----------
def doc_title(c, lang='ko'):
    """[문서 i] 뒤에 붙는 제목. 질문에 기관명이 들어가므로 제목에 기관명과 규정명을 둔다.
    영어(결정 56·57): 번역 조항 레코드의 org_en·regulation_en."""
    return f"{c['기관']} {c['규정명']}" if lang == 'ko' else f"{c['org_en']} {c['regulation_en']}"

def render_docs(clauses, lang='ko'):
    """clauses: 문맥 순서대로의 조항 레코드 목록 → 문서 블록 문자열. 영어는 번역 조항(text = 영어 본문)."""
    head = '문서' if lang == 'ko' else 'Document'
    return '\n\n'.join(f"[{head} {i}] {doc_title(c, lang)}\n{c['text']}" for i, c in enumerate(clauses, 1))

# ---------- 생성 템플릿 후보 T1~T4 (claude/프롬프트_템플릿_후보.md, 결정 ④) ----------
# 문구는 후보 문서 그대로. 구성 요소 사이 구분은 빈 줄 하나("\n\n")로 둔다.
TPL_I = ('다음 문서만 근거로 질문에 답하십시오. 답변 끝에 근거가 된 조항을 [근거: 문서 번호, 조항] 형식으로 적으십시오. '
         '문서에서 답을 찾을 수 없으면 "문서에 없음"이라고만 답하십시오.')
TPL_R = '답변 끝에 [근거: 문서 번호, 조항]을 적고, 답이 없으면 "문서에 없음"이라고 답하십시오.'
TPL_S_EX = 'You are EXAONE model from LG AI Research, a helpful assistant.'
# 영어 비교셋용 T1 직역 (결정 57). 영어 생성은 T1만 쓴다(템플릿은 결정 ㊻에서 한국어 16bit 출력으로 고정).
TPL_I_EN = ('Answer the question using only the documents below. At the end of your answer, cite the clause you relied on '
            'in the form [Source: Document number, clause]. If the answer cannot be found in the documents, '
            'answer only "Not in the documents".')
TEMPLATE_IDS = ('T1', 'T2', 'T3', 'T4')

def build_messages(tid, model_key, docs_block, question, lang='ko'):
    """model_key: qwen3 / exaone / gemma3. 채팅 메시지 목록을 돌려준다(채팅 템플릿 적용은 토크나이저가 한다).
    lang='en'이면 T1 영어판(결정 57)만 허용."""
    if lang == 'en':
        assert tid == 'T1', '영어는 T1만'
        system = (TPL_S_EX + '\n\n' + TPL_I_EN) if model_key == 'exaone' else TPL_I_EN
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': docs_block + '\n\n' + f'Question: {question}'}]
    Q = f'질문: {question}'
    default_sys = TPL_S_EX if model_key == 'exaone' else None
    if tid == 'T1':
        system = (TPL_S_EX + '\n\n' + TPL_I) if model_key == 'exaone' else TPL_I   # Gemma는 템플릿이 user 앞에 붙임
        user = docs_block + '\n\n' + Q
    elif tid == 'T2':
        system, user = default_sys, TPL_I + '\n\n' + docs_block + '\n\n' + Q
    elif tid == 'T3':
        system, user = default_sys, TPL_I + '\n\n' + docs_block + '\n\n' + Q + '\n\n' + TPL_R
    elif tid == 'T4':
        system, user = default_sys, docs_block + '\n\n' + TPL_I + '\n\n' + Q
    else:
        raise ValueError(tid)
    msgs = [{'role': 'system', 'content': system}] if system else []
    return msgs + [{'role': 'user', 'content': user}]

def count_input_tokens(tok, model_key, msgs):
    """채팅 템플릿(생성 프롬프트 포함)을 적용한 실제 입력 토큰 수. Qwen3는 enable_thinking=False."""
    kw = {'enable_thinking': False} if model_key == 'qwen3' else {}
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    return len(tok(text, add_special_tokens=False)['input_ids'])   # BOS 등은 템플릿 문자열에 이미 들어 있음

# ---------- BM25 토큰화 (결정 ㊶: Kiwi 형태소) ----------
KEEP_TAG_PREFIX = ('NNG', 'NNP', 'NNB', 'NR', 'SN', 'SL', 'SH', 'XR', 'VV', 'VA')
_MD = re.compile(r'<br\s*/?>|\|\s*-{3,}\s*|[|]')

_kiwi = None
def kiwi():
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    return _kiwi

def bm25_tokens(text):
    """명사·수사·숫자·외국어·한자·어근·동사/형용사 어간만 남긴다. 숫자의 천 단위 쉼표는 지운다(25,000 → 25000).
    마크다운 표 기호와 <br>은 공백으로 바꾼 뒤 분석한다."""
    t = _MD.sub(' ', text)
    out = []
    for tok in kiwi().tokenize(t):
        if tok.tag.startswith(KEEP_TAG_PREFIX):
            f = tok.form
            if tok.tag == 'SN':
                f = f.replace(',', '')
            elif tok.tag == 'SL':
                f = f.lower()
            out.append(f)
    return out

def index_text(c):
    """인덱스에 넣는 글: 조항 본문(text, 개정 주석 제거본). 기관명·규정명 제목은 넣지 않는다(내용 기준 검색, 결정 ㊶)."""
    return c['text']

def package_versions(names):
    from importlib.metadata import version, PackageNotFoundError
    v = {}
    for n in names:
        try:
            v[n] = version(n)
        except PackageNotFoundError:
            v[n] = None
    return v
