# quantize_all.py — 16bit 기준 GGUF 변환 + 5수준 양자화 (한 모델씩 순서대로, 이어하기 가능)
# 사용법 (Anaconda Prompt, ragex 환경):  python quantize_all.py
#   - 다운로드가 끝난 모델만 처리하고, 이미 만든 파일은 건너뜁니다 → 다른 모델 다운로드가 끝나면 다시 실행하면 됩니다.
#   - 모든 명령·소요 시간·파일 크기를 quant_log.csv 에 남깁니다 (3.2절·부록·bpw 계산용).
import csv, datetime, os, subprocess, sys, time

# ===== 경로 설정: 실제 위치와 다르면 여기만 고치세요 =====
LLAMA_DIR = r"C:\labex\llama.cpp"                                    # llama.cpp 소스 폴더 (커밋 23b0202)
QUANTIZE  = os.path.join(LLAMA_DIR, r"build\bin\Release\llama-quantize.exe")
CONVERT   = os.path.join(LLAMA_DIR, "convert_hf_to_gguf.py")
MODEL_DIR = r"C:\labex\models"                                       # download_models.py 로 받은 폴더
OUT_DIR   = r"C:\labex\models\gguf"
# ============================================================

# (HF 폴더, 출력 이름, 16bit 기준 형식) — 결정 ①
MODELS = [
    ("Qwen3-4B",        "qwen3-4b",     "bf16"),
    ("EXAONE-3.5-2.4B", "exaone3.5-2.4b", "f16"),
    ("gemma-3-4b-it",   "gemma3-4b-it", "bf16"),
]
QTYPES = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M"]   # 주 실험, imatrix 없음
LOG = os.path.join(OUT_DIR, "quant_log.csv")


WRAPPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "convert_wrapper.py")


def run(cmd, step, model, out_path):
    # 임시 이름(.part)으로 만든 뒤 성공했을 때만 최종 이름으로 바꾼다 → 실패한 반쪽 파일이 남아 건너뛰어지는 일을 막음
    tmp = out_path + ".part"
    if os.path.exists(tmp):
        os.remove(tmp)
    cmd = [tmp if c == out_path else c for c in cmd]
    print(f"\n[{step}] {model}\n  $ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    dt = time.time() - t0
    if rc == 0 and os.path.exists(tmp):
        os.replace(tmp, out_path)
    size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.datetime.now().isoformat(timespec="seconds"),
                                model, step, rc, f"{dt:.0f}", size, " ".join(cmd)])
    if rc != 0:
        sys.exit(f"[실패] {step} {model} (종료 코드 {rc}) — 위 오류 메시지를 확인하세요.")
    print(f"  → 완료 {dt/60:.1f}분, {size/1e9:.2f} GB", flush=True)


for p in (QUANTIZE, CONVERT, WRAPPER):
    if not os.path.exists(p):
        sys.exit(f"[경로 오류] {p} 가 없습니다. 스크립트 맨 위 경로 설정을 고치세요.")
os.makedirs(OUT_DIR, exist_ok=True)
if not os.path.exists(LOG):
    with open(LOG, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["time", "model", "step", "returncode", "seconds", "bytes", "command"])

for hf_folder, name, ftype in MODELS:
    src = os.path.join(MODEL_DIR, hf_folder)
    if not os.path.exists(os.path.join(src, "config.json")):
        print(f"\n[건너뜀] {hf_folder}: 아직 다운로드되지 않았습니다.")
        continue
    if any(f.endswith(".incomplete") for _, _, fs in os.walk(src) for f in fs):
        print(f"\n[건너뜀] {hf_folder}: 다운로드가 진행 중입니다.")
        continue

    ref = os.path.join(OUT_DIR, f"{name}-{ftype.upper()}.gguf")       # 16bit 기준
    if not os.path.exists(ref):
        run([sys.executable, WRAPPER, CONVERT, src, "--outtype", ftype, "--outfile", ref],
            f"convert-{ftype}", name, ref)
    for q in QTYPES:
        out = os.path.join(OUT_DIR, f"{name}-{q}.gguf")
        if not os.path.exists(out):
            run([QUANTIZE, ref, out, q], f"quantize-{q}", name, out)

print("\n=== 현재 만들어진 파일 ===")
for f in sorted(os.listdir(OUT_DIR)):
    if f.endswith(".gguf"):
        print(f"  {f:40s} {os.path.getsize(os.path.join(OUT_DIR, f))/1e9:6.2f} GB")
