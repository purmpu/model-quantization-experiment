# 양자화는 정답보다 근거를 먼저 잃는가?

한국어 문서 기반 RAG에서 양자화 비트 수에 따른 **정확도-충실도 격차**를 분석한 졸업논문(순천향대학교 AI·빅데이터학과, 2026)의 실험 코드입니다.
llama.cpp로 소형 LLM 3종을 비트 수별로 양자화하고, 정답을 맞힌 응답이 근거 문서에 충실한지(비근거 부가 주장 G1, 인용 불일치 G2)를 함께 측정합니다.

| 항목 | 내용 |
|---|---|
| 모델 | Qwen3-4B(비추론 모드), EXAONE 3.5 2.4B Instruct, Gemma 3 4B IT |
| 가중치 양자화 | 16bit 기준(Qwen3·Gemma BF16, EXAONE F16), Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M |
| KV 캐시 양자화 | F16, Q8_0, Q4_0 (+ 가중치×KV 2×2). EXAONE은 헤드 크기 80이 양자화 KV 블록(32)으로 나누어지지 않아 제외 |
| 평가셋 | 한국어 500문항(일반 400, 정답 없음 50, 반사실 점검 50) + 영어 비교셋 150문항. 사후 검수에서 일반 13문항을 삭제해 분석에는 한국어 387·영어 117 일반 문항을 씀(`configs/excluded_items.json`) |
| 문맥 | 오라클 문맥, 문서 수 k = 3 / 5 / 10, 최대 8,192토큰 |
| 실험 환경 | Windows, RTX 4060 Ti (VRAM 8GB), RAM 16GB, Python 3.11 |

---

## 1. 저장소에 들어 있는 것 / 빠진 것

**들어 있음**

- `scripts/` 데이터 생성 → 생성 → 채점 → 판정 → 분석 전체 스크립트
- `models/*.py`, `models/revisions.txt` 모델 다운로드·변환·양자화 스크립트와 사용한 모델 버전(sha)
- `configs/` 프롬프트 템플릿 선택 결과, 판정 시스템 프롬프트, 제외 문항, 상한 도달 처리 규칙
- `data/` 변환된 규정 텍스트, 조항 코퍼스, 검색 인덱스, 평가셋, 오라클 문맥 (원본 HWP·PDF 제외)
- `runs/` 생성 출력, 규칙 채점, G1 판정 라벨 → **GPU 없이 분석 단계를 다시 돌릴 수 있습니다**
- `results/` 논문의 표·그림·통계
- `human/` G1 판정의 사람 대조 자료 (3절 참고)
- `environment.yml`, `requirements_lock.txt`, `llama_cpp_commit.txt`

**빠져 있음 (직접 준비해야 함, 2절 참고)**

| 빠진 것 | 이유 | 준비 방법 |
|---|---|---|
| `llama.cpp/` | 외부 저장소 | 2-3절 |
| `models/` 가중치, `models/gguf/*.gguf` | 수십 GB, 양자화 모델 파일은 배포하지 않음 | 2-4절, 2-5절 |
| `tools/` (pyhwp, 별도 버전 transformers) | 외부 패키지 | 2-7절 |
| `data/raw/` 원본 규정 HWP·PDF | 원본 문서는 배포하지 않음 | 2-8절 |
| `logs/`, `runs/**/raw/` | 로컬 경로·세션 정보가 남는 실행 기록 | 다시 실행하면 생성됨 |

이 저장소에는 API 키나 토큰이 들어 있지 않습니다. 필요한 인증은 모두 각자 로그인해서 씁니다(2-4절, 2-9절).

---

## 2. 클론한 사람이 채워야 할 것

### 2-1. 폴더 위치 ⚠️ 가장 먼저

스크립트는 기본 경로를 `C:\labex`로 가정합니다. 둘 중 하나를 고르세요.

**(가) `C:\labex`에 클론 — 수정할 것 없음 (권장)**

```bat
git clone https://github.com/purmpu/model-quantization-experiment.git C:\labex
```

**(나) 다른 위치에 클론 — 아래를 바꿔야 함**

| 위치 | 바꿀 것 |
|---|---|
| 대부분의 스크립트 | 실행할 때 `--root <클론 경로>` 인자를 붙입니다 |
| `scripts/08_build_contexts.py`, `scripts/09_english_set.py` | `--models-dir <클론 경로>\models` 인자를 붙입니다 |
| `scripts/llama_runner.py` 13행 | `LLAMA_BIN = r'<클론 경로>\llama.cpp\build\bin\Release'` |
| `models/quantize_all.py` 8·11·12행 | `LLAMA_DIR`, `MODEL_DIR`, `OUT_DIR` |

> `llama_runner.py`는 `llama-server.exe`, `llama-fit-params.exe`를 부르므로 **Windows 기준**입니다. Linux에서는 `.exe`를 빼고 `LLAMA_BIN`을 `build/bin`으로 바꿔야 합니다.

### 2-2. Python 환경

```bat
conda env create -f environment.yml
conda activate ragex
```

- PyTorch는 CUDA 13.0 빌드(`torch==2.14.1+cu130`)입니다. `environment.yml`에 PyTorch 인덱스를 넣어 두었습니다. 다른 CUDA 버전이면 이 줄을 맞게 바꾸세요.
- 실제 설치된 pip 패키지 목록은 `requirements_lock.txt`에 있습니다.

### 2-3. llama.cpp (커밋 고정)

실험은 llama.cpp 커밋 `23b0202a189c44a54625aadcb37a946dd1d6278d`로 했습니다.

```bat
cd C:\labex
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 23b0202a189c44a54625aadcb37a946dd1d6278d
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

빌드가 끝나면 `llama.cpp\build\bin\Release\llama-server.exe`가 있어야 합니다.

### 2-4. Hugging Face 로그인과 Gemma 약관 동의

1. https://huggingface.co/google/gemma-3-4b-it 에서 약관에 동의합니다.
2. 본인 토큰으로 로그인합니다. **토큰은 저장소에 넣지 마세요.**

```bat
hf auth login
```

### 2-5. 모델 받기 (논문과 같은 버전으로)

`models/download_models.py`는 **실행 시점의 최신 버전**을 받고 그 sha를 `revisions.txt`에 덧붙입니다.
논문과 같은 버전을 받으려면 `revisions.txt`의 sha를 지정해 받으세요.

```bat
cd C:\labex\models
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --local-dir Qwen3-4B
hf download LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct --revision ccce25bd39c141fe053e0bc75818a8f5fe962802 --local-dir EXAONE-3.5-2.4B
hf download google/gemma-3-4b-it --revision 093f9f388b31de276ce2de164bdc2081324b9767 --local-dir gemma-3-4b-it
```

### 2-6. GGUF 변환·양자화

```bat
cd C:\labex\models
python quantize_all.py
```

- 결과: `models\gguf\{모델}-{BF16|F16|Q8_0|Q6_K|Q5_K_M|Q4_K_M|Q3_K_M}.gguf` (18개, 합계 약 60GB — 디스크 여유를 확인하세요)
- 변환은 원본 가중치를 RAM에 올립니다. RAM 16GB에서는 **다른 무거운 작업과 동시에 돌리지 마세요.**
- 실측 bpw: `scripts/bpw.py` → `models/gguf/bpw.csv`

### 2-7. 보조 도구 (특정 단계에서만)

| 필요한 단계 | 도구 | 설치 |
|---|---|---|
| `03_convert_all.py` (원본 → 마크다운) | pyhwp 0.1b15 소스 | `scripts/README_rag_data.md` 1절 |
| `13_pilot_exaone_check.py` | transformers 5.1.0 별도 설치 | `pip install --target C:\labex\tools\tf510 --no-deps transformers==5.1.0` 후 `set "PYTHONPATH=C:\labex\tools\tf510"` |

### 2-8. 원본 규정 문서 (선택)

공공기관 인사·복무·여비 규정 원본(HWP·PDF)은 올리지 않았습니다.
변환 결과(`data/converted/`)와 조항 코퍼스(`data/corpus/`)가 들어 있으므로 **05단계부터는 원본 없이 실행됩니다.**
03·04단계(변환·조항 분할)부터 다시 하려면 `data/raw/manifest_draft_v2.csv`의 파일명·기관·개정일대로 원본을 구해 `data/raw/{복무,여비,인사}/`에 넣으세요.

### 2-9. G1 LLM 판정 (선택)

`40_judge_g1.py`는 API 키가 아니라 **Claude Code CLI(`claude -p`)를 구독 로그인 상태로** 호출합니다.

- 판정 모델: `claude-haiku-5-5`, `--effort low`
- 시스템 프롬프트: `configs/judge_g1_system.txt`
- `claude`가 PATH에 없으면 `--claude <실행 파일 경로>`로 지정합니다.
- 판정 결과(`runs/judge/g1_labels.jsonl`)가 이미 들어 있으므로, **분석만 재현할 때는 다시 판정할 필요가 없습니다.**
- `41_judge_g1_ragas.py`(주장 분해식 재판정)와 `configs/judge_g1_ragas_system.txt`는 준비만 하고 **실행하지 않았습니다.** 논문 결과에는 쓰이지 않습니다(논문 Ⅴ장 5절 향후 연구).

---

## 3. 사람 대조 자료 (`human/`)

G1 LLM 판정을 사람 판정과 대조한 자료입니다. 논문에는 **Haiku 양성 판정의 정밀도 77.8%(14/18)만** 보고했고, κ와 재현율은 보고하지 않았습니다(논문 Ⅲ장 6절, Ⅴ장 3절 6·7항).

| 파일 | 내용 | 논문에 쓴 것 |
|---|---|---|
| `label_sheet.xlsx` | 사람 대조 표본 540건(한국어 18셀 × 30건) 판정 시트 | — |
| `table_review.html` | 2차 판정 중 표가 든 6건을 표 형태로 다시 보여 준 재검토 화면 | `human_pass2`에 반영 |
| `human_key.jsonl` | 표본 대응표(조건·문항·Haiku 판정) | — |
| `human_labels.jsonl` | 저자 1인의 판정. `human_pass1`은 1차 블라인드 판정으로, 판정 기준을 잘못 이해해 **무효 처리**했습니다. `human_pass2`는 Haiku 양성 23건을 Haiku 판정을 본 상태에서 다시 판정한 것입니다(동의 14, 비동의 4, 판정 불가 5) | `human_pass2` → 정밀도 |
| `blind2_sheet.html`, `blind2_key.jsonl` | 표본 중 결함 문항 응답 14건을 뺀 526건의 블라인드 재판정 시트와 대응표 | 재판정을 하지 않아 결과 없음 |

`62_blind_relabel.py`는 블라인드 재판정 시트를 만들고, `63_blind_kappa.py`는 그 결과로 κ·재현율을 계산하는 스크립트입니다. 재판정을 하지 않았으므로 **63은 실행하지 않았습니다.**

---

## 4. 실행 순서

모든 명령은 `C:\labex`에서 `conda activate ragex` 상태로 실행합니다.

### 4-A. 분석만 재현 (GPU·모델 불필요, 2-1·2-2절만 준비)

| 순서 | 스크립트 | 출력 | 논문 |
|---|---|---|---|
| 1 | `python scripts\50_analyze.py` | `results/tables/T4-0~T4-4`, 그림 | Ⅳ장 1~4절, Table 8~11·13~18 |
| 2 | `python scripts\55_stats.py` | `T4-S1_holm.csv`, `T4-S2_mixed.csv` | 통계 검정(Holm, 혼합효과 회귀) |
| 3 | `python scripts\55b_rq3_covariates.py` | `T4-S5_rq3_covariates.csv` | 부록 A-8, Table A10·A11 |
| 4 | `python scripts\56_rq4_bc.py` | `T4-S3`, `T4-S4` | Ⅳ장 4절 H4-b·H4-c |
| 5 | `python scripts\57_review_sens.py` | `T5-1~T5-6` | 부록 A-7 민감도 분석 |
| 6 | `python scripts\58_fig_en.py` | `results/figures/Fig1_ko_en.png`, `Fig2_en_en.png` | Fig. 1·2 (영문 라벨) |
| 7 | `python scripts\59_irrelevant_cite.py` | `T4-5_irrelevant_cite.csv` | Ⅳ장 1절 Table 12 (보조 지표) |

규칙 채점부터 다시 하려면 1번 앞에 `python scripts\30_score_rules.py`를 실행합니다(`runs/main` → `runs/scores`).

### 4-B. 전체 재현 (2절 전부 준비)

| 단계 | 스크립트 | 하는 일 |
|---|---|---|
| 데이터 | `03_convert_all.py` → `04_split_clauses.py` | 원본 → 마크다운 → 조항 코퍼스 (`scripts/README_rag_data.md`) |
| | `05_build_index.py` | BGE-M3 + BM25 검색 인덱스 (GPU) |
| | `06_pilot_items.py`, `07_main_items.py`, `07b_finalize_items.py` | 평가셋 조립·검수 반영 |
| | `08_build_contexts.py`, `09_english_set.py` | 오라클 문맥(k=3/5/10), 영어 비교셋 |
| 파일럿 | `10_pilot_template.py` → `11_pilot_select_template.py` | 템플릿 선택 (16bit 기준 출력만 사용) |
| | `12_pilot_bench.py`, `13_pilot_exaone_check.py` | 속도·VRAM 측정(부록 Table A12), EXAONE 변환 점검 |
| 생성 | `20_generate.py` | 본 실험 생성 (`--stages main en kv ...`, 이어하기 지원) |
| 채점 | `30_score_rules.py` | 정확도·G2 등 규칙 채점 |
| 판정 | `40_judge_g1.py` | G1 LLM 판정 (2-9절) |
| 사람 대조 | `60_human_sample.py` | 사람 대조 표본 540건 추출·시트 생성 (3절) |
| 분석 | 4-A 표 | |

각 스크립트의 입력·출력·규칙은 파일 맨 위 주석에 적혀 있습니다. 인자는 `python scripts\<파일> -h`로 확인하세요.

> **메모리 주의:** 16bit 기준 Qwen3·Gemma는 8GB VRAM을 넘으므로, `llama_runner.py`가 `llama-fit-params`로 정한 `-ngl` 값(실험에서는 23)으로 GPU+CPU를 나눠 띄웁니다. 직접 지정하려면 `20_generate.py --ngl N`을 쓰세요. 생성(`20`)과 인덱스 생성(`05`)은 둘 다 GPU를 쓰므로 동시에 돌리지 마세요.

---

## 5. 재현성 설정

| 항목 | 값 | 위치 |
|---|---|---|
| llama.cpp | 커밋 `23b0202a` | `llama_cpp_commit.txt` |
| 모델 버전 | HF sha | `models/revisions.txt` |
| 프롬프트 템플릿 | T1 | `configs/template_selected.json` |
| 문맥 길이 / 최대 생성 길이 | 8,192 / 1,024 토큰 | `20_generate.py` 기본값, `configs/truncation_rule.md` |
| 생성 설정 | temperature 0, top_k 1, seed 20261012, flash attention on | `runs/main/*/*.meta.json` |
| 상한 도달 응답 | 그대로 채점 | `configs/truncation_rule.md` |
| 부트스트랩 | 2,000회, 시드 20261012 | 분석 스크립트 |
| 제외 문항 | 사후 검수 제외 13문항 | `configs/excluded_items.json` |
| 판정 모델 | claude-haiku-5-5, effort low | `runs/judge/g1_meta.json` |

---

## 6. 라이선스와 이용 조건

- 모델 가중치는 각 모델의 라이선스를 따릅니다: Qwen3-4B는 Apache License 2.0, EXAONE 3.5 2.4B는 EXAONE AI Model License Agreement 1.1 - NC(상업적 이용 불가), Gemma 3는 Gemma Terms of Use. 이 저장소는 모델 파일과 양자화 파일을 포함하지 않습니다.
- `data/`의 규정 텍스트와 평가셋은 ALIO(공공기관 경영정보 공개시스템)에 공시된 각 기관 규정을 변환·가공한 것으로, 원 규정의 이용 조건을 따릅니다.
- 이 저장소 코드의 라이선스: _(작성자가 정해서 `LICENSE` 파일을 추가하세요)_
