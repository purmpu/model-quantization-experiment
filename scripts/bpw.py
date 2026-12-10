"""실측 bpw 계산: GGUF 텐서의 원소 수와 바이트 수로 bits per weight를 구한다.

bpw = 8 * (모든 텐서 바이트 합) / (모든 텐서 원소 수 합)
메타데이터(토크나이저 등)는 제외한다. 파일은 메모리 매핑으로 읽으므로 RAM에 통째로 올리지 않는다.

실행:  python scripts\\bpw.py
출력:  results\\tables\\T3-2_bpw.csv, models\\gguf\\bpw.csv (같은 내용)
"""
import csv
import re
import sys
from pathlib import Path

from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
GGUF_DIR = ROOT / "models" / "gguf"
OUT1 = ROOT / "results" / "tables" / "T3-2_bpw.csv"
OUT2 = GGUF_DIR / "bpw.csv"

LEVELS = ["BF16", "F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M"]


def level_of(name: str) -> str:
    up = name.upper()
    for lv in LEVELS:
        if re.search(rf"[-_.]{lv}\.GGUF$", up):
            return lv
    return "?"


def main() -> None:
    files = sorted(GGUF_DIR.rglob("*.gguf"))
    if not files:
        sys.exit(f"GGUF 파일이 없습니다: {GGUF_DIR}")
    rows = []
    for f in files:
        r = GGUFReader(str(f), "r")
        n_el = 0
        n_by = 0
        emb_el = 0
        emb_by = 0
        for t in r.tensors:
            n_el += int(t.n_elements)
            n_by += int(t.n_bytes)
            if t.name == "token_embd.weight":
                emb_el, emb_by = int(t.n_elements), int(t.n_bytes)
        bpw = 8 * n_by / n_el
        bpw_ne = 8 * (n_by - emb_by) / (n_el - emb_el) if emb_el else bpw
        rows.append({
            "file": f.relative_to(GGUF_DIR).as_posix(),
            "level": level_of(f.name),
            "n_params": n_el,
            "tensor_bytes": n_by,
            "bpw": round(bpw, 3),
            "bpw_no_token_embd": round(bpw_ne, 3),
            "file_bytes": f.stat().st_size,
        })
        print(f"{rows[-1]['file']:60s} {rows[-1]['level']:7s} bpw {bpw:6.3f}  (임베딩 제외 {bpw_ne:6.3f})")
        del r
    for out in (OUT1, OUT2):
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"저장: {OUT1}, {OUT2} ({len(rows)}개 파일)")


if __name__ == "__main__":
    main()
