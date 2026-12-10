# 텍스트 PDF(한글에서 PDF로 저장한 규정) → 마크다운   (v2, 2026-10-13)
# - 표 구조: PyMuPDF find_tables(strategy='lines')  / 셀 글자: pdfplumber (균등 배분 자간에 강함)
# - 가로 2단 인쇄(한 장에 두 쪽): 가로가 세로보다 길면 왼쪽·오른쪽 반쪽을 따로 읽는다
# - 띄어쓰기: 공백 글리프가 없으면 글자 간격(글자 크기의 0.22배 초과)으로 띄어쓰기를 복원한다
# - 쪽 번호·반복 머리말/꼬리말 제거
# - 줄 잇기: 다음 줄이 조·항·호·목·장·별표·※·< 로 시작하면 줄바꿈 유지. 아니면 앞 줄이 오른쪽 끝까지
#   찼을 때 이어 붙인다. 앞 줄 끝에 공백 글리프가 있으면 띄우고, 없으면 붙인다(단어 중간 줄바꿈).
#   공백 글리프가 거의 없는 PDF는 줄 끝 글자가 조사·어미이면 띄운다(추정 규칙, 결정 기록 ㉜).
import sys, re, collections, pymupdf, pdfplumber
src, out = sys.argv[1:3]
GAP = 0.22
MARK = re.compile(r'^\s*(제\s*\d+\s*조(의\s*\d+)?\s*[\(（]|제\s*\d+\s*장|[①-⑳]|\d+\.\s*\S|[가-하]\.\s*\S|\[별\s*표|【별\s*표|\[별\s*지|【별\s*지|<별\s*표|부\s*칙|※|<|\|)')
MOK = re.compile(r'^\s*([가-하]|\d+)\.\s')
PAGENO = re.compile(r'^[\s\-–—]*\d{1,3}[\s\-–—]*$|^[\s\-–—]*\d{1,3}\s*/\s*\d{1,3}[\s\-–—]*$')
ENDS = set('은는이가을를에의로와과고며여서다도만한된할될및등면나써게지')

doc = pymupdf.open(src); plb = pdfplumber.open(src)
# 공백 글리프 비율로 "띄어쓰기 없는 PDF" 판별
tot = sp = 0
for pg in list(doc)[:5]:
    for b in pg.get_text('rawdict')['blocks']:
        for l in b.get('lines', []):
            for s in l['spans']:
                for c in s['chars']: tot += 1; sp += c['c'] == ' '
SPACELESS = sp / max(tot, 1) < 0.12

def inside(b, r): return b[0] >= r[0]-2 and b[1] >= r[1]-2 and b[2] <= r[2]+2 and b[3] <= r[3]+2
def cell_text(page, bb):
    t = page.crop(bb).extract_text(x_tolerance=2) or ''
    return '<br>'.join(re.sub(r'\s+', ' ', x).strip() for x in t.split('\n') if x.strip()).replace('|', '/')
def table_md(t, ppage):
    R = len(t.rows); C = t.col_count
    xs = [next((t.rows[r].cells[c] for r in range(R) if t.rows[r].cells[c]), None) for c in range(C)]
    real = [c for c in t.cells if c]; grid = []
    for r in range(R):
        row = []; ry = t.rows[r].bbox
        for c in range(C):
            b = t.rows[r].cells[c]
            if b is None and xs[c]:  # 병합으로 가려진 칸: 그 위치를 덮는 실제 셀 값을 반복
                cx = (xs[c][0] + xs[c][2]) / 2; cy = (ry[1] + ry[3]) / 2
                b = next((rb for rb in real if rb[0] <= cx <= rb[2] and rb[1] <= cy <= rb[3]), None)
            row.append(cell_text(ppage, b) if b else '')
        grid.append(row)
    lines = ['| ' + ' | '.join(r) + ' |' for r in grid]
    lines.insert(1, '|' + ' --- |' * C)
    return '\n'.join(lines)
def line_text(l):
    ch = [c for s in l['spans'] for c in s['chars']]
    size = max((s['size'] for s in l['spans']), default=10)
    o = ''
    for i, c in enumerate(ch):
        if i and c['c'] != ' ' and ch[i-1]['c'] != ' ' and (c['bbox'][0] - ch[i-1]['bbox'][2]) / size > GAP:
            o += ' '
        o += c['c']
    return o

# 가상 쪽: 가로 2단 인쇄면 반쪽씩
vpages = []
for i, pg in enumerate(doc):
    R = pg.rect
    if R.width > R.height * 1.2:
        mid = (R.x0 + R.x1) / 2
        vpages += [(i, pymupdf.Rect(R.x0, R.y0, mid, R.y1)), (i, pymupdf.Rect(mid, R.y0, R.x1, R.y1))]
    else:
        vpages.append((i, R))

items = []; edge = collections.Counter()
for vi, (i, clip) in enumerate(vpages):
    pg = doc[i]; H = pg.rect.height
    tabs = [t for t in pg.find_tables(strategy='lines', clip=clip).tables]
    for t in tabs: items.append([vi, t.bbox[1], 'table', table_md(t, plb.pages[i])])
    for b in pg.get_text('rawdict', clip=clip)['blocks']:
        if b.get('type') == 1:
            items.append([vi, b['bbox'][1], 'image', '<그림: 이미지, 텍스트 없음>']); continue
        for l in b.get('lines', []):
            if any(inside(l['bbox'], t.bbox) for t in tabs): continue
            s = line_text(l)
            if not s.strip(): continue
            y0, y1 = l['bbox'][1], l['bbox'][3]
            if PAGENO.match(s): continue                       # 쪽 번호
            if y0 < 60 or y1 > H - 60: edge[re.sub(r'\d+', '#', s.strip())] += 1
            items.append([vi, y0, 'line', (s, l['bbox'][2], l['bbox'][0], y0, y1, H)])
# 여러 쪽 위·아래 끝에 반복되는 줄(머리말·꼬리말) 제거
rep = {k for k, v in edge.items() if v >= max(3, len(vpages) * 0.3)}
items = [it for it in items if not (it[2] == 'line' and (it[3][3] < 60 or it[3][4] > it[3][5] - 60)
                                    and re.sub(r'\d+', '#', it[3][0].strip()) in rep)]
items.sort(key=lambda x: (x[0], x[1]))

right = {}
for vi in set(x[0] for x in items):
    ls = [v for q, _, k, v in items if q == vi and k == 'line']
    if ls: right[vi] = sorted(v[1] for v in ls)[int(len(ls) * 0.9)]
outl = []; prev_full = False; prev_raw = ''
for vi, _, kind, v in items:
    if kind != 'line':
        outl += ['', v, '']; prev_full = False; prev_raw = ''; continue
    s, x1 = v[0], v[1]
    cont = bool(outl and outl[-1] and prev_full and not MARK.match(s))
    if (not cont and outl and outl[-1] and prev_raw and MOK.match(s)
            and not s[:1].isspace() and not re.search(r'[.:;)>」｣]\s*$', prev_raw)):
        cont = True   # "다. 다만…": 문장 끝 '다.'가 줄머리에 온 경우
    if cont:
        if prev_raw.endswith(' '): sep = ' '
        elif SPACELESS: sep = ' ' if prev_raw.rstrip()[-1:] in ENDS else ''
        else: sep = ''
        outl[-1] = outl[-1].rstrip() + sep + s.strip()
    else:
        outl.append(s.rstrip() if MARK.match(s) else s.strip())
    prev_full = x1 >= right[vi] - 20; prev_raw = s
text = re.sub(r'\n{3,}', '\n\n', '\n'.join(x.rstrip() for x in outl))
open(out, 'w', encoding='utf-8').write(text)
print(f'pages {len(doc)} (virtual {len(vpages)}) spaceless={SPACELESS} removed_headers={len(rep)}')
