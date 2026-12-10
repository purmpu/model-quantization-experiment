# 04_split_clauses.py — 변환된 규정(.md)을 조·항·별표 단위로 나눈다 (2026-10-13)
# 입력: conv/{주제}/{파일}.md, manifest(파일→기관)  출력: documents.jsonl, clauses.jsonl
# 규칙(결정 기록 ㉖·㉙·㉞, RAG_구축계획 5절):
#  - 본문 = 실제 제1조(목차·부칙 시행일 제외)부터 첫 '부칙' 전까지. 부칙 뒤의 별표만 따로 단위로 만든다(별지 서식 제외).
#  - 기본 단위는 조. 조가 길면(본문 MAXC자 초과) 항 묶음으로 나눈다. 별표는 별표 하나가 한 단위.
#  - 형식: 항·호·목 기호가 있으면 조항형, 없으면 서술문, 별표는 표. 조문 안 표는 has_table=True
#    (정답이 표 셀에서 나오면 문항 단계에서 '표'로 태그).
#  - text_raw: 원문 그대로 / text: 모델 입력용(개정 이력 주석 제거, '삭제' 표시는 유지)
import sys, os, re, json, glob, csv
CONV, MANIFEST, OUT = sys.argv[1:4]
PREFIX = sys.argv[4] if len(sys.argv) > 4 else 'D'   # 본 평가셋 D, 템플릿 선택용 P
MAXC = 900   # 조 하나를 한 단위로 둘 최대 글자 수(어림: 한국어 약 500~600토큰). 넘으면 항 묶음으로 분할
CIRC = '①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳'
ART = re.compile(r'^\s*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?\s*[\(（]([^)）\n]*)[\)）]?(.*)$')
ART_DEL = re.compile(r'^\s*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?\s*(삭\s*제.*)$')
CHAP = re.compile(r'^\s*제\s*\d+\s*(장|절|관)\b')
BUCHIK = re.compile(r'^\s*부\s*칙')
BYUL = re.compile(r'^\s*[\[【<〈(]?\s*별\s*표\s*(?:제\s*)?(\d+)?(?:\s*[-－의]\s*(\d+))?\s*(?:호)?\s*[\]】>〉)]?')
BYULJI = re.compile(r'^\s*[\[【<〈(]?\s*별\s*지')
HANG = re.compile(r'^\s*([' + CIRC + '])')
HO = re.compile(r'^\s*(\d+)\.\s|^\s*[가-하]\.\s')
NOTE = re.compile(r'\s*(?:[<〈＜][^<>〈〉＜＞\n]{0,40}?\d{2,4}\s*[.\-]\s*\d{1,2}\s*[.\-]\s*\d{1,2}\.?[^<>〈〉＜＞\n]{0,40}[>〉＞]'   # <개정 2025.02.17.>, <단서신설 2025. 9. 19.> 등 날짜가 든 꺾쇠 주석
                  r'|[<〈＜]\s*(?:개정|신설|전문개정|일부개정|본조신설|제목개정|종전)[^>〉＞]*[>〉＞]'
                  r'|\(\s*(?:개정|신설|전문개정|본조신설|단서신설)\s*[\d.,\s~·]+[^)]*\)'
                  r'|\[\s*(?:본조신설|전문개정|개정|신설|제목개정|시행일|종전|본조|조번호)[^\]]*\])')
SKIP_TITLE = re.compile(r'목적|정의|적용\s*범위|^적용$|^용어')

# 일반 규칙: 괄호(<>, [], (), 〈〉) 안에 개정 관련 단어와 날짜(또는 '…에서 이동')가 함께 있으면 개정 이력 주석으로 보고 지운다
DATE = r'\d{2,4}\s*[.\-년]\s*\d{1,2}\s*[.\-월]\s*\d{1,2}'
KW = r'(?:개정|신설|이동|전면|전문|조명|제목|종전|본조|전조|조항|단서|일부)'
NOTE2 = re.compile(r'\s*(?:<|〈|＜|\[|\()(?=[^<>〈〉＜＞\[\]()\n]{0,60}(?:>|〉|＞|\]|\)))'
                   r'(?=[^<>〈〉＜＞\[\]()\n]*' + KW + r')(?=[^<>〈〉＜＞\[\]()\n]*(?:' + DATE + r'|에서\s*이동))'
                   r'[^<>〈〉＜＞\[\]()\n]{0,60}(?:>|〉|＞|\]|\))')
def clean(t):
    t = NOTE.sub('', t)
    t = NOTE2.sub('', t)
    t = re.sub(r'\s*\(\s*\d{4}\s*\.\s*\d{1,2}\s*\.\s*\d{1,2}\s*\.?\s*\)', '', t)   # 날짜만 든 괄호 (개정일 표기)
    t = re.sub(r'\s*\[\s*제\s*\d+\s*(?:조|항|호)(?:의\s*\d+)?\s*(?:로|으로)\s*이동\s*\]', '', t)
    return re.sub(r'[ \t]+\n', '\n', t).strip()

org = {}
for r in csv.DictReader(open(MANIFEST, encoding='utf-8-sig')):
    if r.get('용도', 'main') == 'excluded': continue
    org[r['file'].replace('\\', '/').rsplit('.', 1)[0]] = (r['기관'], r['원본형식'], r['규정명'])

docs, units = [], []
files = sorted(glob.glob(os.path.join(CONV, '*', '*.md')))
files = [f for f in files if os.path.basename(os.path.dirname(f)) in ('복무', '여비', '인사')]
files = [f for f in files if f"{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)[:-3]}" in org]  # manifest에서 excluded인 파일 제외
for di, f in enumerate(files, 1):
    topic = os.path.basename(os.path.dirname(f)); base = os.path.basename(f)[:-3]
    key = f'{topic}/{base}'
    inst, fmt, rname = org[key]
    doc_id = f'{PREFIX}{di:02d}'
    t = open(f, encoding='utf-8').read()
    st = [m.start() for m in re.finditer(r'^\s*제\s*1\s*조\s*[\(（](?!시행)[^\n]*', t, re.M)
          if len(t[m.start():t.find('\n', m.start())]) >= 25 or True]
    # 목차 줄(제1조(목적) 뒤에 본문이 없는 짧은 줄)을 건너뛴다: 뒤에 제2조가 이어지는 '긴' 본문 제1조를 고른다
    start = 0
    for s in st:
        line = t[s:t.find('\n', s) if t.find('\n', s) > 0 else len(t)]
        nxt = t[s:s + 400]
        if len(line.strip()) >= 25 or re.search(r'\n[^\n|]{25,}', nxt[:200]):
            start = s; break
    # 본문 끝: '부칙' 줄, 뒤집혀 추출된 '칙<…>'/'부' 한 글자 줄, 또는 부칙의 시행일 조항 중 가장 먼저 나오는 것
    ends = [mm for mm in [re.search(r'^\s*부\s*칙', t[start:], re.M),
                          re.search(r'^\s*칙\s*[<〈(]', t[start:], re.M),
                          re.search(r'^\s*부\s*$', t[start:], re.M),
                          re.search(r'^\s*(?:제\s*1\s*조\s*[\(（]\s*시행일|[\(（]\s*시행일\s*[\)）]|①\s*[\(（]\s*시행일)', t[start:], re.M)] if mm]
    m = min(ends, key=lambda x: x.start()) if ends else None
    body = t[start:start + m.start()] if m else t[start:]
    tail = t[start + m.start():] if m else ''
    docs.append(dict(doc_id=doc_id, 기관=inst, 주제=topic, 규정명=rname, 원본형식=fmt, 파일=os.path.basename(f)[:-3]))

    # --- 조 단위로 모으기 ---
    arts = []; cur = None
    for line in body.split('\n'):
        ma = ART.match(line); md = ART_DEL.match(line)
        if ma and re.match(r'\s*(?:에|의|을|를|와|과|으로|로|에서|및|등)(?:\s|$|따|의|해|관|규|정)', ma.group(4) or ''):
            ma = None   # 예: '「모자보건법」 제10조(임산부…)에 따른'이 줄머리에 온 경우 → 조 제목 아님
        if ma or md:
            g = ma or md
            no, sub = g.group(1), g.group(2)
            title = ma.group(3).strip() if ma else ''
            cur = dict(no=int(no), sub=int(sub) if sub else None, title=title, lines=[line], deleted=bool(md and not ma))
            arts.append(cur); continue
        if CHAP.match(line) and not line.strip().startswith('|'):
            continue  # 장·절 제목 줄은 버린다
        if cur is not None: cur['lines'].append(line)

    for a in arts:
        aid = f"{doc_id}-A{a['no']:03d}" + (f"b{a['sub']}" if a['sub'] else '')
        label = f"제{a['no']}조" + (f"의{a['sub']}" if a['sub'] else '') + (f"({a['title']})" if a['title'] else '')
        raw = '\n'.join(a['lines']).strip()
        # 제목 줄이 '제1조(목적)'만 있고 본문이 다음 줄인 경우(굵은 제목 분리) 한 줄로 붙임
        raw = re.sub(r'^(\s*제\s*\d+\s*조(?:의\s*\d+)?\s*\([^)\n]*\))\s*\n(?!\s*[' + CIRC + r'|])', r'\1 ', raw)
        has_table = any(l.lstrip().startswith('|') for l in raw.split('\n'))
        # 항 분리
        segs = []; buf = []; hno = None
        for l in raw.split('\n'):
            first_line = not segs and not buf
            mh = HANG.match(l) if not first_line else None
            # 첫 줄 안에 '① …'이 붙어 있으면(제3조(…) ① …) 그 줄 전체를 ①항으로 본다
            if first_line:
                ins = re.search(r'\)\s*([' + CIRC + '])', l)
                buf.append(l); hno = CIRC.index(ins.group(1)) + 1 if ins else None; continue
            if mh:
                segs.append((hno, buf)); buf = [l]; hno = CIRC.index(mh.group(1)) + 1
            else:
                buf.append(l)
        segs.append((hno, buf))
        hangs = [h for h, _ in segs if h]
        structured = bool(hangs) or any(HO.match(l) for l in raw.split('\n')[1:])
        # 호가 한 줄에 붙어 추출된 경우('…경우2. 업무의…'): '1. '과 '2. '가 차례로 나오면 조항형
        structured = structured or bool(re.search(r'(?<![\d.])1\.\s+\S.{2,}?(?<![\d.])2\.\s+\S', raw[len(label):], re.S))
        form = '조항형' if structured else '서술문'
        refs = sorted(set(re.findall(r'제\s*\d+\s*조(?:\s*의\s*\d+)?(?:\s*제\s*\d+\s*항)?|별표\s*(?:제\s*)?\d+\s*(?:호)?|[「｢][^」｣]+[」｣]', raw)))
        eligible = not a['deleted'] and not SKIP_TITLE.search(a['title']) and len(clean(raw)) - len(label) >= 15 and not re.match(r'^\s*삭\s*제', clean(raw)[len(label):].strip())
        common = dict(doc_id=doc_id, 기관=inst, 주제=topic, 규정명=rname, 원본형식=fmt, 조번호=a['no'], 조의=a['sub'],
                      조제목=a['title'], 형식=form, has_table=has_table, 참조=refs, qa_eligible=eligible, deleted=a['deleted'])
        body_len = len(clean(raw))
        if body_len <= MAXC or len(segs) <= 1:
            units.append(dict(clause_id=aid, label=label, 항=hangs, text=clean(raw), text_raw=raw, **common))
        else:
            # 항 묶음 분할: 머리(조 제목+전문)는 첫 묶음에 붙이고, 이어지는 항을 MAXC 안에서 묶는다
            groups = []; g = []; glen = 0
            for h, lines in segs:
                s = '\n'.join(lines); L = len(clean(s))
                if g and glen + L > MAXC:
                    groups.append(g); g = []; glen = 0
                g.append((h, s)); glen += L
            if g: groups.append(g)
            for gi, g in enumerate(groups):
                hs = [h for h, _ in g if h]
                rng = (f"{hs[0]:02d}" + (f"-{hs[-1]:02d}" if len(hs) > 1 else '')) if hs else f"p{gi}"
                txt_raw = '\n'.join(s for _, s in g)
                if gi > 0:  # 나눈 뒤 묶음에도 조 제목을 머리에 달아 단독으로 읽히게 한다
                    txt_raw = f"{label} (이어서)\n" + txt_raw
                units.append(dict(clause_id=f"{aid}-H{rng}", label=label + (f" {CIRC[hs[0]-1]}" + (f"~{CIRC[hs[-1]-1]}" if len(hs) > 1 else '') if hs else ''),
                                  항=hs, text=clean(txt_raw), text_raw=txt_raw, split_from=aid, **common))

    # --- 별표 ---
    blocks = []; curb = None
    for line in tail.split('\n'):
        mb = BYUL.match(line)
        if mb and ('별표' in line.replace(' ', '')[:8]) and not re.search(r'별표\s*(?:제\s*)?\d*\s*호?\s*(?:와|과|에|의|를|은|는|로)\b', line[:20]):
            curb = dict(no=mb.group(1), sub=mb.group(2), lines=[line]); blocks.append(curb); continue
        if BYULJI.match(line): curb = None; continue
        if curb is not None: curb['lines'].append(line)
    for bi, b in enumerate(blocks, 1):
        raw = '\n'.join(b['lines']).strip()
        if '삭제' in raw[:60] and len(raw) < 80: continue
        n = int(b['no']) if b['no'] else bi
        has_tab = '|' in raw
        title_m = re.search(r'\n\s*([^\n|]{4,60}(?:표|기준|구분|지급표|일수표|기준표|정액표))\s*(?:\(|\n)', raw)
        bsub = f"b{int(b['sub'])}" if b.get('sub') else ''
        units.append(dict(clause_id=f"{doc_id}-T{n:02d}{bsub}", label=f"별표 {n}" + (f"-{int(b['sub'])}" if b.get('sub') else '') + (f" {title_m.group(1).strip()}" if title_m else ''),
                          항=[], text=clean(raw), text_raw=raw, doc_id=doc_id, 기관=inst, 주제=topic, 규정명=rname, 원본형식=fmt,
                          조번호=None, 조의=None, 조제목=None, 형식='표', has_table=has_tab, 참조=[], qa_eligible=has_tab and len(clean(raw)) >= 40, deleted=False))


def split_big_table(u):
    # 표 단위가 BIGT자를 넘으면 머리글 행을 반복하며 행 묶음으로 나눈다
    lines = u['text'].split('\n')
    ti = [i for i, l in enumerate(lines) if l.lstrip().startswith('|')]
    if not ti: return [u]
    pre = '\n'.join(lines[:ti[0]]).strip(); post = '\n'.join(lines[ti[-1]+1:]).strip()
    rows = [lines[i] for i in ti]
    head = rows[:2] if len(rows) > 1 and re.match(r'^\|(\s*---\s*\|)+$', rows[1].strip()) else rows[:1]
    body = rows[len(head):]
    out = []; cur = []; L = 0
    for r in body:
        if cur and L + len(r) > MAXC: out.append(cur); cur = []; L = 0
        cur.append(r); L += len(r)
    if cur: out.append(cur)
    res = []
    for k, rr in enumerate(out, 1):
        txt = (pre + ('\n' if pre else '') + ('(이어서)\n' if k > 1 else '') + '\n'.join(head + rr)
               + (('\n' + post) if (k == len(out) and post) else ''))
        v = dict(u); v.update(clause_id=f"{u['clause_id']}-R{k:02d}", label=u['label'] + f" ({k}/{len(out)})",
                              text=txt, split_from=u['clause_id'])
        res.append(v)
    return res
def split_big_text(u):
    # 항 하나가 BIGT자를 넘으면 호(1. 2. …) 경계에서 나눈다
    lines = u['text'].split('\n'); out = []; cur = []; L = 0
    for l in lines:
        if cur and L + len(l) > MAXC and HO.match(l): out.append(cur); cur = []; L = 0
        cur.append(l); L += len(l)
    if cur: out.append(cur)
    if len(out) == 1: return [u]
    res = []
    for k, ll in enumerate(out, 1):
        v = dict(u); v.update(clause_id=f"{u['clause_id']}-P{k:02d}", label=u['label'] + f" ({k}/{len(out)})",
                              text=(f"{u['label']} (이어서)\n" if k > 1 else '') + '\n'.join(ll), split_from=u.get('split_from', u['clause_id']))
        res.append(v)
    return res
# 원본 규정의 조 번호 중복(예: 제62조가 두 번) → 뒤의 것에 d2를 붙이고, 인용으로 구분할 수 없으므로 문항 대상에서 제외
seen = {}; dupbase = set()
for u in units:
    base = u.get('split_from', u['clause_id']) if u.get('조번호') is not None else u['clause_id']
    key = (u['doc_id'], base, u.get('조제목'))
    seen.setdefault((u['doc_id'], base), set()).add(u.get('조제목'))
for (d, base), titles in seen.items():
    if len(titles) > 1: dupbase.add((d, base))
order = {}
for u in units:
    base = u.get('split_from', u['clause_id']) if u.get('조번호') is not None else u['clause_id']
    if (u['doc_id'], base) in dupbase:
        ts = order.setdefault((u['doc_id'], base), [])
        if u.get('조제목') not in ts: ts.append(u.get('조제목'))
        k = ts.index(u.get('조제목')) + 1
        if k > 1:
            u['clause_id'] = u['clause_id'].replace(base, f"{base}d{k}", 1)
            if 'split_from' in u: u['split_from'] = f"{base}d{k}"
        u['qa_eligible'] = False; u['dup_number'] = True
BIGT = int(MAXC * 1.5)
units2 = []
for u in units:
    if len(u['text']) > BIGT:
        units2 += split_big_table(u) if u['형식'] == '표' or u['text'].count('\n|') > 3 else split_big_text(u)
    else:
        units2.append(u)
units = units2
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'documents.jsonl'), 'w', encoding='utf-8') as w:
    for d in docs: w.write(json.dumps(d, ensure_ascii=False) + '\n')
with open(os.path.join(OUT, 'clauses.jsonl'), 'w', encoding='utf-8') as w:
    for u in units:
        u['chars'] = len(u['text']); w.write(json.dumps(u, ensure_ascii=False) + '\n')
print(len(docs), 'docs', len(units), 'units')
