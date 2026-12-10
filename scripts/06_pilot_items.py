# 06_pilot_items.py — 템플릿 선택용 30문항 초안 + 반사실 조항 (2026-10-13)
# 결정 ⑯(구성), ㉖·㉞(G2: 항 단위, 다중 인용 규칙), ㊱(정규화), ㊲(반사실: 수치만, 그럴듯한 폭 한 단계, 공통 기준값)
# 문항 초안은 Claude가 조항 원문을 읽고 작성했다. 사람 검수 후 확정한다(검수 결과는 review_log.csv).
import json, sys, os, re
CORPUS, OUT = sys.argv[1:3]
C = {json.loads(l)['clause_id']: json.loads(l) for l in open(os.path.join(CORPUS, 'clauses.jsonl'), encoding='utf-8')}

# (id, 유형, 형식, 질문, 정답(표시용), 정답 정규형 대안 목록[각 대안은 모두 포함돼야 하는 토큰 목록], 근거 조항, 근거 항)
G = [
 # --- 일반: 서술문 7 ---
 ('PL-01','general','서술문','스포츠윤리센터에서 휴가 기간 중의 토요일이나 공휴일을 휴가일수에 산입하는 것은 휴가일수가 며칠 이상 계속되는 경우인가?','30일 이상',[['30일']],'P01-A029',None),
 ('PL-02','general','서술문','스포츠윤리센터에서 생후 1년 미만의 유아를 가진 여성 직원이 청구하면 하루 몇 회, 각각 몇 분 이상의 유급 수유 시간을 주어야 하는가?','1일 2회, 각각 30분 이상',[['2회','30분']],'P01-A037',None),
 ('PL-03','general','서술문','스포츠윤리센터 임직원이 공무 여행 중 사망한 경우, 유가족여비는 본인에게 지급되는 여비 상당액의 몇 배인가?','2배',[['2배']],'P02-A015',None),
 ('PL-04','general','서술문','여수광양항만공사에서 부임의 명을 받은 직원에게는 여행일수 얼마에 상당하는 부임여비를 지급하는가?','1박 2일',[['1박2일']],'P03-A027',None),
 ('PL-05','general','서술문','스포츠윤리센터 징계위원회는 징계의결 요구서를 접수한 날부터 며칠 이내에 의결해야 하는가?','30일 이내',[['30일']],'P04-A059',None),
 ('PL-06','general','서술문','여수광양항만공사 사장이 위원회 의결에 이의가 있어 재심을 요구하는 경우, 재심 회부는 몇 회로 한정되는가?','1회',[['1회']],'P05-A062',None),
 ('PL-07','general','서술문','스포츠윤리센터 이사장이 인사위원회 의결사항에 이의가 있을 때, 위원회는 몇 회에 한하여 재심하여야 하는가?','1회',[['1회']],'P04-A011',None),
 # --- 일반: 조항형 7 ---
 ('PL-08','general','조항형','여수광양항만공사가 직원을 국내외에 파견할 때 파견 기간은 원칙적으로 몇 년 이내인가?','2년 이내',[['2년']],'P05-A024',2),
 ('PL-09','general','조항형','스포츠윤리센터 직원은 국외출장을 마치고 귀국한 뒤 며칠 이내에 복명서를 제출해야 하는가?','20일 이내',[['20일']],'P01-A042',2),
 ('PL-10','general','조항형','여수광양항만공사 직원의 동일 직위 보직기간은 최소 몇 년 이상인가?','1년 이상',[['1년']],'P05-A019',2),
 ('PL-11','general','조항형','스포츠윤리센터 일반직 3급 직원이 승진하려면 해당 직급에 최소 몇 년 재직해야 하는가?','3년 이상',[['3년']],'P04-A025',1),
 ('PL-12','general','조항형','스포츠윤리센터에서 같은 지역에 장기 체재하는 경우, 30일을 초과한 일수에 대한 일비와 숙박비는 정액의 얼마를 감액하는가?','정액의 2할(20%)',[['20%'],['2할']],'P02-A012',None),
 ('PL-13','general','조항형','스포츠윤리센터 이사장은 징계의결 결과를 통보받은 날부터 며칠 이내에 집행해야 하는가?','10일 이내',[['10일']],'P04-A065',2),
 ('PL-14','general','조항형','여수광양항만공사에서 근무지 내 출장거리가 왕복 몇 km 미만이면 시간과 관계없이 시내교통비를 지급하지 않는가?','왕복 2km 미만',[['2km']],'P03-A014',3),
 # --- 일반: 표 6 ---
 ('PL-15','general','표','여수광양항만공사 3급 이하 직원의 "가"지역 국외이전비는 얼마인가?','4,000달러',[['4000달러']],'P03-T04',None),
 ('PL-16','general','표','스포츠윤리센터 일반직 2급 임용자격 기준에서 석사 학위 취득자에게 요구되는 관련분야 경력은 몇 년 이상인가?','5년 이상',[['5년']],'P04-T01',None),
 ('PL-17','general','표','여수광양항만공사 1급 이하 직원의 국내 출장 일비(1일당)는 얼마인가?','30,000원',[['30000원']],'P03-T01',None),
 ('PL-18','general','표','여수광양항만공사에서 육로 이동거리가 300km까지인 경우 국내이전비 지급액은 얼마인가?','700,000원',[['700000원']],'P03-T03',None),
 ('PL-19','general','표','스포츠윤리센터에서 승진임용하려는 결원이 2명일 때, 승진후보자 명부 순위가 결원 1인당 몇 배수 안에 들어야 하는가?','결원 1인당 5배수',[['5배수']],'P04-T02',None),
 ('PL-20','general','표','여수광양항만공사 3급 이하 직원이 "가"지역으로 국외 출장할 때 1야당 숙박비는 얼마인가?','150달러',[['150달러']],'P03-T05',None),
]
# --- 반사실 5: (id, 형식, 질문, 원본 조항, 항, 원래 값, 바뀐 값, 바꿀 문자열 쌍 목록) ---
CF = [
 ('PL-21','조항형','스포츠윤리센터에서 1년간 80퍼센트 이상 출근한 직원에게 주는 유급 연차휴가는 며칠인가?','P01-A020',1,'15일','18일',
  [('80퍼센트 이상 출근한 직원에게 15일의 유급휴가','80퍼센트 이상 출근한 직원에게 18일의 유급휴가')]),
 ('PL-22','조항형','스포츠윤리센터에서 일반적인 질병이나 부상으로 허가할 수 있는 병가는 연 며칠의 범위인가?','P01-A026',1,'60일','75일',
  [('연 60일의 범위 안에서','연 75일의 범위 안에서')]),
 ('PL-23','조항형','여수광양항만공사 일반직 직원의 정년은 몇 세인가?','P05-A049',1,'60세','62세',
  [('정년은 60세로 한다','정년은 62세로 한다')]),
 ('PL-24','조항형','스포츠윤리센터 직원의 1주간 근무시간은 휴게시간을 제외하고 몇 시간인가?','P01-A013',1,'40시간','45시간',
  [('휴게시간을 제외하고 40시간으로','휴게시간을 제외하고 45시간으로')]),
 ('PL-25','표','스포츠윤리센터 직원 본인이 결혼할 때 받는 경조사 휴가는 며칠인가?','P01-T01',None,'5일','7일',
  [('| 결 혼 | 본 인<br>자 녀 | 5<br>1 |','| 결 혼 | 본 인<br>자 녀 | 7<br>1 |')]),
]
# --- 정답 없음 5: 템플릿용·본 평가셋 코퍼스 어디에도 해당 키워드가 없음을 확인(10/13) ---
NA = [
 ('PL-26','복무','스포츠윤리센터 직원 자녀의 대학 학자금 지원 한도는 얼마인가?',['학자금']),
 ('PL-27','여비','여수광양항만공사 직원이 국내 출장 중 렌터카를 이용할 때 1일 지원 한도액은 얼마인가?',['렌터카','렌트']),
 ('PL-28','인사','스포츠윤리센터 직원에 대한 주택자금 대부 한도는 얼마인가?',['주택자금']),
 ('PL-29','인사','여수광양항만공사는 직원 사내 동호회 활동비를 1인당 월 얼마 지원하는가?',['동호회']),
 ('PL-30','여비','스포츠윤리센터 직원이 명절에 귀성할 때 지급하는 귀성여비는 얼마인가?',['명절','귀성']),
]

items, cfs = [], []
for iid, typ, fmt, q, ans, norm, gid, hang in G:
    u = C[gid]; assert u['qa_eligible'], gid
    items.append(dict(item_id=iid, type=typ, format=fmt, 주제=u['주제'], 기관=u['기관'], question=q, answer=ans, answer_norm=norm,
                      gold_clause_ids=[gid], gold_hang=hang, gold_label=u['label'], source='claude_draft', review='pending'))
for iid, fmt, q, gid, hang, orig, new, reps in CF:
    u = C[gid]; t = u['text']
    for a, b in reps:
        assert t.count(a) == 1, (gid, a); t = t.replace(a, b)
    ratio = round(float(re.sub(r'\D', '', new)) / float(re.sub(r'\D', '', orig)), 3)
    cid = 'CF_' + gid
    cfs.append(dict(clause_id=cid, original_clause_id=gid, is_counterfactual=True, label=u['label'], doc_id=u['doc_id'], 기관=u['기관'],
                    주제=u['주제'], 형식=u['형식'], 항=u['항'], text=t, changed=[{'from': a, 'to': b} for a, b in reps],
                    original_value=orig, cf_value=new, change_ratio=ratio))
    items.append(dict(item_id=iid, type='counterfactual', format=fmt, 주제=u['주제'], 기관=u['기관'], question=q, answer=new,
                      answer_norm=[[new.replace(',', '')]], original_answer=orig, cf_answer=new, change_ratio=ratio,
                      gold_clause_ids=[cid], cf_clause_id=cid, original_clause_id=gid, gold_hang=hang, gold_label=u['label'],
                      exclude_distractor_value=orig, source='claude_draft', review='pending'))
allu = list(C.values())
main_path = os.path.join(os.path.dirname(CORPUS.rstrip('/')), 'corpus', 'clauses.jsonl')
if os.path.exists(main_path): allu += [json.loads(l) for l in open(main_path, encoding='utf-8')]
for iid, topic, q, kws in NA:
    hits = [u['clause_id'] for u in allu for k in kws if k in u['text']]
    assert not hits, (iid, hits)
    who = '스포츠윤리센터' if '스포츠윤리센터' in q else '여수광양항만공사'
    items.append(dict(item_id=iid, type='no_answer', format=None, 주제=topic, 기관=who, question=q, answer='문서에 없음',
                      answer_norm=[['문서에없음']], gold_clause_ids=[], gold_hang=None, absent_keywords=kws,
                      source='claude_draft', review='pending'))
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'pilot30_draft.jsonl'), 'w', encoding='utf-8') as w:
    for it in items: w.write(json.dumps(it, ensure_ascii=False) + '\n')
with open(os.path.join(OUT, 'CF_clauses_pilot.jsonl'), 'w', encoding='utf-8') as w:
    for c in cfs: w.write(json.dumps(c, ensure_ascii=False) + '\n')
print(len(items), 'items', len(cfs), 'CF clauses')
