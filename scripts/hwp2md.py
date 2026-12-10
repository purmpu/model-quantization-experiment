# 본문은 hwp5txt 결과, 표는 hwp5html 결과에서 행·열·병합을 복원해 <표> 자리에 순서대로 끼워 넣는다.
import sys, re
from lxml import etree
txt_path, html_path, out_path = sys.argv[1:4]
ns={'x':'http://www.w3.org/1999/xhtml'}
tree=etree.parse(html_path, etree.XMLParser(recover=True))
def cell(td):
    ps=td.xpath('.//x:p',namespaces=ns)
    parts=[re.sub(r'\s+',' ',''.join(p.itertext())).strip() for p in ps] if ps else [''.join(td.itertext())]
    return '<br>'.join(x for x in parts if x).replace('|','/')
def to_md(t):
    rows=t.xpath('./x:tr|./x:tbody/x:tr',namespaces=ns); grid={}
    for r,tr in enumerate(rows):
        c=0
        for td in tr.xpath('./x:td|./x:th',namespaces=ns):
            while (r,c) in grid: c+=1
            rs=int(td.get('rowspan',1)); cs=int(td.get('colspan',1)); v=cell(td)
            for i in range(rs):
                for j in range(cs): grid[(r+i,c+j)]=v   # 병합 셀은 값을 각 칸에 반복
            c+=cs
    R=max(k[0] for k in grid)+1; C=max(k[1] for k in grid)+1
    lines=['| '+' | '.join(grid.get((r,c),'') for c in range(C))+' |' for r in range(R)]
    lines.insert(1,'|'+' --- |'*C)
    return '\n'.join(lines)
tables=[to_md(t) for t in tree.xpath('//x:table',namespaces=ns)]
text=open(txt_path,encoding='utf-8').read()
it=iter(tables)
text=re.sub(r'<표>', lambda m: next(it,'<표: 복원 실패>'), text)
text=text.replace('<그림>','<그림: 스캔 이미지, 텍스트 없음>')
open(out_path,'w',encoding='utf-8').write(text)
print(len(tables),'tables;', text.count('<그림'),'images')
