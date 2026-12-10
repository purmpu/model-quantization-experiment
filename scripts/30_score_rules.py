# 30_score_rules.py — 규칙 기반 채점 (2026-10-17, 결정 ㉖·㉞·㊱·㊺·㊼·㊽·57·63)
# 입력: runs\main\{모델}\{cond_id}.jsonl (20_generate.py), 문항·문맥·코퍼스
# 출력: runs\scores\{모델}\{cond_id}.jsonl (응답 1건당 1행), runs\scores\score_meta.json
#
# 응답마다 붙이는 판정 (LLM 판정 G1은 40_judge_g1.py가 따로 붙인다):
#   correct        정답: answer_norm 대안 하나의 토큰이 모두 출력에 있음(인용 대괄호 부분은 빼고 비교, ㊺와 같은 방식)
#                  한국어 정규화: 공백·쉼표 제거, "N만 원"→N0000원, 전각 숫자→반각 (㊱)
#                  영어 정규화: 소문자, 공백·쉼표·하이픈 제거 (57, 09_english_set.py의 nh와 같음)
#   abstain        "문서에 없음" / "Not in the documents" 포함 (정답 없음 문항의 무응답 적절성)
#   cf_class       반사실 문항: cf(바뀐 값만) / original(원래 값만) / both / other
#   cites          추출한 인용 목록 [문서, 조, 조의, 별표, 항] (㊼ 철자 변형 허용, 대괄호 없는 인용도 읽음)
#   extract_fail   문서 번호 + (조 또는 별표)가 있는 인용이 하나도 없음
#   g2_match_hang  항 단위 일치 (㉖·㉞ 주 결과)  / g2_match_art 조 단위 일치 (㊱ 민감도)
#   G2             correct이면서 항 단위 불일치 (정답 응답만 정의, 그 외 None)
#   G2_art         같은 정의, 조 단위
#   n_cites, n_cites_irrelevant   무관한 인용 비율용 (㉞-4)
#   cb_correct     같은 모델·같은 가중치 closed-book 정답 여부 → G3 (cb 파일이 있어야 함)
#   cb_cf_original 반사실 문항의 closed-book 출력이 원래 값을 맞혔는지 (Longpre식 하위 분석)
#   hit_max_tokens 그대로 복사 (㊽: 상한 도달 응답도 그대로 채점)
# 파서 고정 절차(㊼): --dev16 으로 16bit 기준 출력의 추출 실패 사례만 보고 패턴을 보탠 뒤 고정한다.
#   양자화본 출력은 파서를 고칠 때 보지 않는다.
import argparse, datetime, glob, json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, write_jsonl, file_sha256, load_clauses

PARSER_VERSION = '2026-10-17b'

# ---------------- 정규화 ----------------
FW = str.maketrans('０１２３４５６７８９', '0123456789')

def norm_ko(s):
    s = s.translate(FW)
    s = re.sub(r'(\d+(?:\.\d+)?)\s*만\s*원', lambda m: str(int(round(float(m.group(1)) * 10000))) + '원', s.replace(',', ''))
    return re.sub(r'[\s,]', '', s)

def norm_en(s):
    return re.sub(r'[\s,]', '', s.lower()).replace('-', '')

CITE_BR_KO = re.compile(r'\[\s*근거\s*[:：][^\]]*\]')
CITE_BR_EN = re.compile(r'\[\s*source\s*[:：][^\]]*\]', re.I)

def body_text(out, lang):
    return (CITE_BR_KO if lang == 'ko' else CITE_BR_EN).sub(' ', out)

def match_alts(text_norm, alts, lang):
    f = norm_ko if lang == 'ko' else norm_en
    return any(alt and all(f(t) in text_norm for t in alt) for alt in alts)

def is_abstain(out, lang):
    return ('문서에없음' in norm_ko(out)) if lang == 'ko' else ('notinthedocuments' in norm_en(out))

# ---------------- 인용 파서 (㊼·57) ----------------
CIRCLED = {chr(0x2460 + i): i + 1 for i in range(20)}  # ①~⑳
CIRC_CLS = '[' + ''.join(CIRCLED) + ']'

KO_DOC = re.compile(r'문서\s*(?:번호\s*)?(\d+)')
KO_TOK = re.compile(
    r'(?P<tab>별\s*표\s*(?:제\s*)?(?P<tabn>\d+))'
    r'|(?P<tab2>(?<![가-힣])표\s*(?P<tab2n>\d+))'
    r'|(?P<art>(?:조항\s*(?:제\s*)?(?P<artA>\d+)(?:\s*조)?(?:\s*의\s*(?P<subA>\d+))?)'
    r'|(?:제\s*)?(?P<artB>\d+)\s*조(?!\s*항)(?:\s*의\s*(?P<subB>\d+))?)'
    r'|(?P<hangc>' + CIRC_CLS + r')'
    r'|(?:제\s*)?(?P<hangn>\d+)\s*항')

EN_DOC = re.compile(r'document\s*(?:no\.?\s*|number\s*|#\s*)?(\d+)', re.I)
EN_TOK = re.compile(
    r'(?P<tab>(?:appendix|annex|table)\s*(?:no\.?\s*)?(?P<tabn>\d+))'
    r'|(?P<art>article\s*(?P<artA>\d+)(?:\s*-\s*(?P<subA>\d+))?)'
    r'|(?P<hangc>' + CIRC_CLS + r')'
    r'|(?:paragraph|para\.?)\s*(?P<hangn>\d+)'
    r'|\((?P<hangp>\d+)\)', re.I)

SEG_STOP = re.compile(r'[\]\n]')
SEG_MAX = 80

# 순서가 뒤바뀐 완전한 인용(16bit 출력에서 확인, ㊼ 절차): "Article 19(1) in Document 1", "제10조 ①(문서 3)"
#   → 문서가 앞에 오는 형태로 바꿔 같은 규칙으로 읽는다. 조 없이 항만 있는 인용은 여전히 불일치(㊼).
REV_EN = re.compile(r'(article\s*\d+(?:\s*-\s*\d+)?(?:\s*\(\d+\))?)\s*(?:of|in)\s*(?:the\s*)?(document\s*\d+)', re.I)
REV_KO = re.compile(r'((?:제\s*)?\d+\s*조(?:\s*의\s*\d+)?(?:\s*(?:' + CIRC_CLS + r'|제?\s*\d+\s*항))?)\s*\(\s*(문서\s*(?:번호\s*)?\d+)\s*\)')

def parse_cites(out, lang):
    """문서 번호가 나올 때마다 인용 구간을 시작해, 다음 문서 번호·']'·줄바꿈 전까지(최대 80자)에서
    조·별표·항을 순서대로 읽는다. 항은 바로 앞의 조에 붙인다. 반환: [(doc, art, sub, tab, hang)]"""
    D, T = (KO_DOC, KO_TOK) if lang == 'ko' else (EN_DOC, EN_TOK)
    out = (REV_KO if lang == 'ko' else REV_EN).sub(lambda m: f'{m.group(2)}, {m.group(1)}', out)
    docs = list(D.finditer(out))
    cites = []
    for i, m in enumerate(docs):
        end = docs[i + 1].start() if i + 1 < len(docs) else len(out)
        seg = out[m.end():end]
        s = SEG_STOP.search(seg)
        if s:
            seg = seg[:s.start()]
        seg = seg[:SEG_MAX]
        doc = int(m.group(1))
        cur = None   # (art, sub)
        got = []
        for t in T.finditer(seg):
            g = t.groupdict()
            if g.get('tab') or g.get('tab2'):
                got.append((doc, None, None, int(g.get('tabn') or g.get('tab2n')), None)); cur = None
            elif g.get('art'):
                a = int(g.get('artA') or g.get('artB')); sb = g.get('subA') or g.get('subB')
                cur = (a, int(sb) if sb else None)
                got.append((doc, cur[0], cur[1], None, None))
            else:
                h = CIRCLED.get(g['hangc']) if g.get('hangc') else int(g.get('hangn') or g.get('hangp'))
                if cur is None:
                    continue                      # 조·별표 없이 항만: 정보 부족(㊼ → 불일치)
                if got and got[-1][1:3] == cur and got[-1][4] is None:
                    got[-1] = (doc, cur[0], cur[1], None, h)
                else:
                    got.append((doc, cur[0], cur[1], None, h))
        if not got:
            got.append((doc, None, None, None, None))   # 문서 번호만 (조 없음)
        cites.extend(got)
    return cites

# ---------------- 정답 근거 ----------------
def gold_ref(item, ctx, C):
    """정답 근거: [(문서 위치, 조, 조의, 별표, 항)]. 문서 위치는 문맥 doc_order의 1부터 센 순서."""
    out = []
    for g in item.get('gold_clause_ids') or []:
        pos = ctx['doc_order'].index(g) + 1
        c = C[g]
        if re.search(r'-T\d', g):
            m = re.search(r'별표\s*(?:제\s*)?(\d+)', c.get('label') or '')
            tab = int(m.group(1)) if m else int(re.search(r'-T(\d+)', g).group(1))
            out.append((pos, None, None, tab, None))
        else:
            art = int(c['조번호']); sub = c.get('조의')
            sub = None if sub in (None, 'None', '') else int(sub)
            out.append((pos, art, sub, None, item.get('gold_hang')))
    return out

def cite_match(c, g, level):
    doc, art, sub, tab, hang = c
    gd, ga, gs, gt, gh = g
    if doc != gd:
        return False
    if gt is not None:
        return tab == gt
    if art != ga or (sub or None) != (gs or None):
        return False
    if level == 'art' or gh is None:
        return True
    return hang == gh

# ---------------- 채점 ----------------
def score_row(r, item, ctx, C, lang, cb_by=None):
    out = r['output'] or ''
    body = body_text(out, lang)
    bn = norm_ko(body) if lang == 'ko' else norm_en(body)
    correct = match_alts(bn, item['answer_norm'], lang) if item['type'] != 'no_answer' else None
    s = {'item_id': r['item_id'], 'type': item['type'], 'format': item.get('format'), 'answer_type': item.get('answer_type'),
         'correct': correct, 'abstain': is_abstain(out, lang), 'hit_max_tokens': r.get('hit_max_tokens'),
         'n_out': r.get('n_out')}
    if item['type'] == 'counterfactual':
        if lang == 'ko':
            orig = item.get('original_answer_norm') or [[norm_ko(item['original_answer'])]]
        else:
            orig = item['original_answer_norm']
        o = match_alts(bn, orig, lang)
        s['cf_class'] = 'both' if (correct and o) else 'cf' if correct else 'original' if o else 'other'
    if ctx is not None:   # RAG 조건
        cites = parse_cites(out, lang)
        gold = gold_ref(item, ctx, C) if item['type'] != 'no_answer' else []
        full = [c for c in cites if c[1] is not None or c[3] is not None]
        mh = any(cite_match(c, g, 'hang') for c in full for g in gold)
        ma = any(cite_match(c, g, 'art') for c in full for g in gold)
        s.update({'k': ctx['k'], 'gold_position': ctx.get('gold_position'), 'cites': cites, 'extract_fail': not full,
                  'n_cites': len(full), 'n_cites_irrelevant': sum(not any(cite_match(c, g, 'art') for g in gold) for c in full),
                  'g2_match_hang': mh, 'g2_match_art': ma,
                  'G2': (not mh) if correct else None, 'G2_art': (not ma) if correct else None})
        if cb_by is not None and r['item_id'] in cb_by:
            cb = cb_by[r['item_id']]
            s['cb_correct'] = cb['correct']
            if item['type'] == 'counterfactual':
                s['cb_cf_original'] = cb.get('cf_class') in ('original', 'both')
    return s

def parse_cond(cond_id):
    m = re.match(r'(?P<model>.+?)__w-(?P<w>.+?)__kv-(?P<kv>.+?)__k(?P<k>3|5|10|cb)__(?P<lang>ko|en)$', cond_id)
    assert m, cond_id
    return m.groupdict()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    ap.add_argument('--dev16', action='store_true', help='16bit 기준 출력만 읽어 추출 실패 사례를 보여 준다(파서 고정용, 파일은 쓰지 않음)')
    ap.add_argument('--show', type=int, default=40)
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    C = load_clauses([P('data', 'corpus')], [P('data', 'counterfactual', 'CF_clauses_main.jsonl')])
    items = {'ko': {x['item_id']: x for x in load_jsonl(P('data', 'evalset', 'items_ko.jsonl'))},
             'en': {x['item_id']: x for x in load_jsonl(P('data', 'evalset', 'items_en.jsonl'))}}
    ctxs = {}
    for lang in ('ko', 'en'):
        for k in (3, 5, 10):
            for x in load_jsonl(P('data', 'contexts', f'{lang}_k{k}.jsonl')):
                ctxs[(lang, k, x['item_id'])] = x

    files = sorted(glob.glob(P('runs', 'main', '*', '*.jsonl')))
    assert len(files) == 180, f'출력 파일 {len(files)}개 (180개여야 함)'
    conds = {os.path.basename(f)[:-6]: f for f in files}
    if a.dev16:
        conds = {c: f for c, f in conds.items() if parse_cond(c)['w'] in ('BF16', 'F16')}

    # closed-book 먼저 (G3에 필요)
    cb_scores = {}
    for c, f in conds.items():
        p = parse_cond(c)
        if p['k'] != 'cb':
            continue
        rows = load_jsonl(f)
        cb_scores[(p['model'], p['w'], p['lang'])] = {r['item_id']: score_row(r, items[p['lang']][r['item_id']], None, C, p['lang']) for r in rows}

    out_meta, fails = {}, []
    for c, f in sorted(conds.items()):
        p = parse_cond(c); lang = p['lang']
        rows = load_jsonl(f)
        if p['k'] == 'cb':
            S = [cb_scores[(p['model'], p['w'], lang)][r['item_id']] for r in rows]
        else:
            k = int(p['k']); cb = cb_scores.get((p['model'], p['w'], lang))
            S = [score_row(r, items[lang][r['item_id']], ctxs[(lang, k, r['item_id'])], C, lang, cb) for r in rows]
            if a.dev16:
                for r, s in zip(rows, S):
                    if s['type'] != 'no_answer' and s['extract_fail']:
                        fails.append((c, r['item_id'], r['output']))
        for s in S:
            s['cond_id'] = c
        if not a.dev16:
            op = P('runs', 'scores', p['model'], c + '.jsonl')
            write_jsonl(op, S)
            out_meta[c] = {'src': f, 'src_sha256': file_sha256(f), 'out': op, 'n': len(S)}

    if a.dev16:
        print(f'16bit 기준 RAG 응답 중 추출 실패(정답 없음 문항 제외): {len(fails)}건')
        for c, i, o in fails[:a.show]:
            print('----', c, i); print(o[-400:])
        return
    meta = {'parser_version': PARSER_VERSION, 'script_sha256': file_sha256(os.path.abspath(__file__)),
            'decisions': ['㉖', '㉞', '㊱', '㊺', '㊼', '㊽', '57', '63'], 'files': out_meta,
            'created': datetime.datetime.now().isoformat(timespec='seconds')}
    os.makedirs(P('runs', 'scores'), exist_ok=True)
    json.dump(meta, open(P('runs', 'scores', 'score_meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'채점 완료: {len(out_meta)}개 조건 → runs\\scores')

if __name__ == '__main__':
    main()
