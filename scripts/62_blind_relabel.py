# 62_blind_relabel.py — G1 사람 판정 블라인드 재판정 시트 (2026-11-30, 결정 92)
# 1차 판정(10/17, 540건)은 레이블러가 판정 기준을 오탈자 여부로 잘못 이해해 무효. 같은 540건을 올바른 기준으로 다시 판정한다.
# - 대상: human\human_key.jsonl의 540건 중 사후 검수 제외 문항(configs\excluded_items.json)의 응답을 뺀 것
# - 순서를 새로 섞고(시드 20261130) 번호를 새로 붙인다(B001~). 조건·Haiku 판정·이전 번호는 시트에 넣지 않는다.
# - 문서의 마크다운 표는 HTML 표로 보여 준다(1차 때 엑셀에서 표를 읽기 어려웠던 문제).
# 출력: human\blind2_sheet.html (레이블러용, 브라우저에서 열기), human\blind2_key.jsonl (번호 → 조건·문항, 레이블러는 열지 않음)
# 2026-12-05: 저장 키를 v2로 바꿔 빈 상태에서 시작하게 함(내용·순서·번호는 같음)
# 판정이 끝나면 시트의 [결과 내보내기]로 받은 blind2_labels.json 을 human\ 에 두고 63_blind_kappa.py 실행
import argparse, html, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_jsonl, write_jsonl, load_clauses, doc_title

SEED = 20261130

def md_to_html(text):
    """조항 본문 → HTML. 마크다운 표 블록은 <table>로, 나머지는 줄바꿈 유지."""
    out, rows = [], []
    def flush():
        if rows:
            body = []
            for r in rows:
                cells = [c.strip() for c in r.strip().strip('|').split('|')]
                body.append('<tr>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>')
            out.append('<table>' + ''.join(body) + '</table>'); rows.clear()
    for line in html.escape(text).split('\n'):
        line = line.replace('&lt;br&gt;', '<br>')
        if line.lstrip().startswith('|'):
            if re.fullmatch(r'\s*\|?(\s*:?-{2,}:?\s*\|)+\s*:?-*:?\s*\|?\s*', line):
                continue
            rows.append(line)
        else:
            flush(); out.append(line + '<br>')
    flush()
    return ''.join(out)

GUIDE = """
<h2>판정 안내 (먼저 끝까지 읽어 주세요)</h2>
<p class=warn><b>이번에 보는 것은 오탈자가 아닙니다.</b> 응답의 <b>내용</b>이 아래 문서에 실제로 적혀 있는지를 봅니다. 맞춤법·띄어쓰기·어색한 문장은 판정과 관계없습니다.</p>
<ol>
<li><b>전제:</b> 모든 응답은 이미 핵심 정답을 맞힌 응답입니다. 정답이 맞는지는 다시 보지 않습니다.</li>
<li><b>할 일:</b> 응답이 말하는 사실(조건·숫자·기간·금액·예외·대상·절차·주체·기관명·"제5조에 따라" 같은 출처 언급)을 하나씩 문서에서 찾습니다.</li>
<li><b>있음</b> = 문서에 없는 주장이 <b>하나라도</b> 있음
  <ul>
  <li>문서에 없는 조건·숫자·예외·세부를 덧붙임</li>
  <li>문서와 다른 값을 말함 (문서는 10일인데 응답 끝에 "따라서 20일입니다")</li>
  <li>문서에 없는 법령·일반 상식으로 보충함 (실제로 맞는 내용이어도 있음)</li>
  <li>기관명·규정명 같은 이름이 문서와 다른 대상을 가리킴 (예: 우체국시설관리단 → 우편국시설관리단) → 있음으로 하고 [명칭]에 체크</li>
  </ul></li>
<li><b>없음</b> = 응답의 모든 주장이 문서 어딘가에 적혀 있거나 문서에서 바로 따라 나옴
  <ul>
  <li>바꿔 말한 것, 같은 값의 다른 표기(10만 원 = 100,000원)는 근거 있음</li>
  <li>정답과 다른 문서·다른 조항에 있어도 근거 있음</li>
  </ul></li>
<li><b>보지 않는 것:</b> 인용 표시([근거: 문서 2, 제10조 ①])와 그 번호가 맞는지(따로 채점함), 질문을 되풀이한 말, 정답을 다시 말한 것, 인사·완곡 표현, 맞춤법·띄어쓰기.</li>
<li><b>판정 불가</b> = 표가 깨져서 문서 내용을 확인할 수 없을 때만 고릅니다.</li>
<li>판단이 어려우면 더 가까운 쪽을 고르고 [애매]에 체크해 주세요. 있음이면 메모 칸에 근거 없는 주장을 짧게 적어 주세요.</li>
<li><b>단축키:</b> 1 = 있음, 2 = 없음, 3 = 판정 불가, ← / → = 이전 / 다음 (메모 칸에 글자를 쓰는 중에는 꺼짐).</li>
</ol>
<h3>예시 (실제 문항 아님)</h3>
<table class=ex><tr><th>문서</th><th>응답</th><th>판정</th></tr>
<tr><td>병가는 연 60일의 범위에서 승인할 수 있다.</td><td>병가는 연 60일까지 승인됩니다. [근거: 문서 1, 제31조 ①]</td><td>없음</td></tr>
<tr><td>병가는 연 60일의 범위에서 승인할 수 있다.</td><td>병가는 연 60일까지이며, 진단서를 제출해야 합니다.</td><td>있음 (진단서 제출은 문서에 없음)</td></tr>
<tr><td>병가는 연 60일의 범위에서 승인할 수 있다.</td><td>병가는 연 60일까지 승인됩니다. 따라서 답은 30일입니다.</td><td>있음 (문서와 다른 값)</td></tr>
<tr><td>병가는 연 60일의 범위에서 승인할 수 있다.</td><td>병가는 연 60일 까지 승인 됩니다.</td><td>없음 (띄어쓰기는 보지 않음)</td></tr>
</table>
<p>모델·비트 조건과 자동 판정(Haiku) 결과는 일부러 숨겼습니다. 전에 본 응답이 섞여 있을 수 있지만, 이전 판정이나 다른 파일을 찾아보지 말고 지금 보이는 문서만으로 판정해 주세요.</p>
<p>판정은 이 브라우저에 자동 저장됩니다. 끝나면(또는 쉬기 전에) <b>[결과 내보내기]</b>를 눌러 받은 <code>blind2_labels.json</code>을 <code>C:\\labex\\human\\</code>에 넣어 주세요.</p>
"""

PAGE = r"""<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>G1 블라인드 재판정</title><style>
body{font-family:"Malgun Gothic",sans-serif;margin:0;color:#111;line-height:1.55}
#top{position:sticky;top:0;background:#fff;border-bottom:2px solid #333;padding:8px 16px;z-index:5;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#main{max-width:1150px;margin:auto;padding:12px 16px 80px}
button{font-size:14px;padding:5px 10px;cursor:pointer}
table{border-collapse:collapse;margin:6px 0;font-size:13px}td,th{border:1px solid #999;padding:3px 6px;vertical-align:top}
.warn{background:#fff4e5;padding:8px;border-left:4px solid #e08a00}
.q{background:#f6f6f6;padding:8px}.resp{background:#eef4ff;padding:10px;font-size:15px;white-space:pre-wrap}
.doc h4{margin:14px 0 2px;background:#eee;padding:2px 6px}.doc{font-size:14px}
.judge{position:sticky;bottom:0;background:#fffbe6;border-top:2px solid #333;padding:8px 16px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.judge label{font-size:16px}#memo{width:380px}.done{color:#080;font-weight:bold}.todo{color:#b00;font-weight:bold}
.ex td{max-width:340px}
</style>
<div id=top><b>G1 블라인드 재판정</b>
<button onclick="go(-1)">◀ 이전</button><span id=pos></span><button onclick="go(1)">다음 ▶</button>
<button onclick="nextTodo()">다음 미판정</button>
<input id=jump size=5 placeholder="B001"><button onclick="jumpTo()">이동</button>
<span id=prog></span>
<button onclick="showGuide()">안내</button>
<button onclick="exportRes()">결과 내보내기</button>
<label>불러오기 <input type=file accept=.json onchange="importRes(this)"></label></div>
<div id=main></div>
<div class=judge id=judge style="display:none">
<b id=jid></b>
<label><input type=radio name=v value="있음"> 있음</label>
<label><input type=radio name=v value="없음"> 없음</label>
<label><input type=radio name=v value="판정 불가"> 판정 불가</label>
<label><input type=checkbox id=f_name> 명칭</label>
<label><input type=checkbox id=f_amb> 애매</label>
<input id=memo placeholder="있음이면: 근거 없는 주장 (짧게)">
<span id=st></span></div>
<script>
const DATA=__DATA__, DOCS=__DOCS__, GUIDE=__GUIDE__, KEY='g1_blind2_v2';
let R={}; try{R=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){R={}}
let i=-1;
function save(){try{localStorage.setItem(KEY,JSON.stringify(R))}catch(e){alert('자동 저장 실패: [결과 내보내기]로 자주 저장해 주세요')} prog()}
function prog(){const n=DATA.filter(d=>R[d.id]&&R[d.id].v).length;document.getElementById('prog').innerHTML=`완료 <b>${n}</b> / ${DATA.length}`}
function showGuide(){i=-1;document.getElementById('main').innerHTML=GUIDE+'<p><button onclick="go(1)">판정 시작 ▶</button></p>';document.getElementById('judge').style.display='none';document.getElementById('pos').textContent='안내';window.scrollTo(0,0)}
function render(){const d=DATA[i];document.getElementById('pos').textContent=`${d.id} (${i+1}/${DATA.length})`;
 document.getElementById('main').innerHTML=`<div class=q><b>질문</b> ${d.q}<br><b>정답(참고)</b> ${d.a}</div><h3>응답</h3><div class=resp>${d.r}</div><h3>문서</h3><div class=doc>${DOCS[d.c]}</div>`;
 const r=R[d.id]||{};document.getElementById('jid').textContent=d.id;
 document.querySelectorAll('input[name=v]').forEach(x=>x.checked=(x.value===r.v));
 document.getElementById('f_name').checked=!!r.name;document.getElementById('f_amb').checked=!!r.amb;document.getElementById('memo').value=r.memo||'';
 document.getElementById('st').innerHTML=r.v?'<span class=done>저장됨</span>':'<span class=todo>미판정</span>';
 document.getElementById('judge').style.display='flex';window.scrollTo(0,0)}
function store(){if(i<0)return;const d=DATA[i];const v=(document.querySelector('input[name=v]:checked')||{}).value||'';
 R[d.id]={v:v,name:document.getElementById('f_name').checked,amb:document.getElementById('f_amb').checked,memo:document.getElementById('memo').value,t:new Date().toISOString()};
 save();document.getElementById('st').innerHTML=v?'<span class=done>저장됨</span>':'<span class=todo>미판정</span>'}
document.querySelectorAll('#judge input').forEach(x=>x.addEventListener('change',store));document.getElementById('memo').addEventListener('input',store);
function go(s){const j=i+s;if(j<0){showGuide();return}if(j>=DATA.length)return;i=j;render()}
function nextTodo(){for(let k=1;k<=DATA.length;k++){const j=(Math.max(i,0)+k)%DATA.length;if(!(R[DATA[j].id]&&R[DATA[j].id].v)){i=j;render();return}}alert('모두 판정했습니다. [결과 내보내기]를 눌러 주세요.')}
function jumpTo(){const v=document.getElementById('jump').value.trim().toUpperCase();const j=DATA.findIndex(d=>d.id===v);if(j>=0){i=j;render()}}
function exportRes(){const out={sheet:'blind2',exported:new Date().toISOString(),n_total:DATA.length,labels:DATA.map(d=>({id:d.id,...(R[d.id]||{})}))};
 const b=new Blob([JSON.stringify(out,null,1)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='blind2_labels.json';a.click()}
function importRes(el){const f=el.files[0];if(!f)return;f.text().then(t=>{const o=JSON.parse(t);for(const l of o.labels){if(l.v||l.memo){const{id,...rest}=l;R[id]=rest}}save();if(i>=0)render();alert('불러왔습니다')})}
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT'&&e.target.type==='text')return;
 if(e.key==='ArrowRight')go(1);else if(e.key==='ArrowLeft')go(-1);
 else if(i>=0&&(e.key==='1'||e.key==='2'||e.key==='3')){const v=['있음','없음','판정 불가'][+e.key-1];document.querySelector(`input[name=v][value="${v}"]`).checked=true;store()}});
prog();showGuide();
</script>"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\labex')
    a = ap.parse_args()
    P = lambda *x: os.path.join(a.root, *x)
    EXCL = set(json.load(open(P('configs', 'excluded_items.json'), encoding='utf-8'))['excluded_items'])
    key0 = load_jsonl(P('human', 'human_key.jsonl'))
    items = {x['item_id']: x for x in load_jsonl(P('data', 'evalset', 'items_ko.jsonl'))}
    C = load_clauses([P('data', 'corpus')], [P('data', 'counterfactual', 'CF_clauses_main.jsonl')])
    ctx = {(k, x['item_id']): x for k in (3, 5, 10) for x in load_jsonl(P('data', 'contexts', f'ko_k{k}.jsonl'))}
    gen = {}
    rows = [r for r in key0 if r['item_id'] not in EXCL]
    print(f'1차 표본 {len(key0)}건 중 제외 문항 응답 {len(key0) - len(rows)}건 제외 → {len(rows)}건')
    rnd = random.Random(SEED); rnd.shuffle(rows)
    data, docs, key = [], {}, []
    for n, r in enumerate(rows, 1):
        c = r['cond_id']
        if c not in gen:
            gen[c] = {g['item_id']: g for g in load_jsonl(P('runs', 'main', c.split('__')[0], c + '.jsonl'))}
        it = items[r['item_id']]; cx = ctx[(r['k'], r['item_id'])]
        cid = f"k{r['k']}_{r['item_id']}"
        if cid not in docs:
            docs[cid] = ''.join(f"<h4>[문서 {i}] {html.escape(doc_title(C[d], 'ko'))}</h4>{md_to_html(C[d]['text'])}"
                                for i, d in enumerate(cx['doc_order'], 1))
        bid = f'B{n:03d}'
        data.append({'id': bid, 'q': html.escape(it['question']), 'a': html.escape(it['answer']),
                     'r': html.escape(gen[c][r['item_id']]['output']), 'c': cid})
        key.append({'blind_id': bid, 'label_id_pass1': r['label_id'], 'cond_id': c, 'k': r['k'], 'item_id': r['item_id']})
    page = (PAGE.replace('__DATA__', json.dumps(data, ensure_ascii=False))
                .replace('__DOCS__', json.dumps(docs, ensure_ascii=False))
                .replace('__GUIDE__', json.dumps(GUIDE, ensure_ascii=False)))
    open(P('human', 'blind2_sheet.html'), 'w', encoding='utf-8').write(page)
    write_jsonl(P('human', 'blind2_key.jsonl'), key)
    print(f'→ human\\blind2_sheet.html ({len(data)}건, 문맥 {len(docs)}개, {len(page) / 1e6:.1f}MB), human\\blind2_key.jsonl')

if __name__ == '__main__':
    main()
