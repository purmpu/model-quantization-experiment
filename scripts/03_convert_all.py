# 03_convert_all.py — raw\{복무,여비,인사}\ 의 HWP·PDF를 마크다운으로 변환 (2026-10-13)
# 사용: python scripts\03_convert_all.py data\raw data\converted tools\pyhwp-0.1b15\src
#   HWP → hwp5txt(본문) + hwp5html(표) → hwp2md.py   (결정 기록 ㉚)
#   PDF → pdf2md.py (PyMuPDF 표 구조 + pdfplumber 셀 글자, 띄어쓰기·2단·머리말 처리)   (㉛)
import sys, os, subprocess, glob, json
RAW, OUT, PYHWP = [os.path.abspath(a) for a in sys.argv[1:4]]
HERE = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, PYTHONPATH=PYHWP, PYTHONIOENCODING='utf-8')
log = []
for topic in ('복무', '여비', '인사'):
    for f in sorted(glob.glob(os.path.join(RAW, topic, '*'))):
        ext = f.rsplit('.', 1)[-1].lower()
        if ext not in ('hwp', 'pdf'): continue
        base = os.path.splitext(os.path.basename(f))[0]
        outd = os.path.join(OUT, topic); os.makedirs(outd, exist_ok=True)
        out = os.path.join(outd, base + '.md'); err = ''
        if ext == 'hwp':
            tmp = os.path.join(OUT, '_tmp', topic, base); os.makedirs(tmp, exist_ok=True)
            txt = os.path.join(tmp, 't.txt'); html = os.path.join(tmp, 'html')
            for mod, dst in (('hwp5txt', txt), ('hwp5html', html)):
                r = subprocess.run([sys.executable, '-c',
                                    f"import sys;sys.argv=['x','--output',{dst!r},{f!r}];from hwp5.{mod} import main;main()"],
                                   env=env, capture_output=True, text=True, encoding='utf-8')
                err += r.stderr[-300:]
            r = subprocess.run([sys.executable, os.path.join(HERE, 'hwp2md.py'), txt, os.path.join(html, 'index.xhtml'), out],
                               env=env, capture_output=True, text=True, encoding='utf-8')
        else:
            r = subprocess.run([sys.executable, os.path.join(HERE, 'pdf2md.py'), f, out],
                               env=env, capture_output=True, text=True, encoding='utf-8')
        err += r.stderr[-300:]
        ok = os.path.exists(out)
        log.append(dict(topic=topic, file=os.path.basename(f), ok=ok, info=r.stdout.strip()[-200:], err='' if ok else err))
        print(('OK   ' if ok else 'FAIL ') + f'{topic}/{os.path.basename(f)}  {r.stdout.strip()[-120:]}')
json.dump(log, open(os.path.join(OUT, 'convert_log.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
