# RAG 문서 데이터 만들기 (2026-10-13, 저녁 갱신)

결정 기록 ㉚·㉛·㉞ 참고. 이 순서대로 실행하면 `data\converted\`와 `data\corpus\`가 다시 만들어진다.
Claude 작업 공간(Linux, Python 3.13)에서 두 번 실행해 결과가 바이트 단위로 같음을 확인했다. PC(Windows, Python 3.11)에서도 같은 결과가 나오는지 한 번 확인할 것.

## 1. 설치 (콘다 환경 `ragex`)

```bat
conda activate ragex
pip install pymupdf==1.28.2 pdfplumber==0.11.10 olefile==0.47
:: pyhwp: pip install 은 최신 setuptools에서 빌드가 실패하므로 소스를 받아 압축만 푼다
mkdir C:\labex\tools
cd C:\labex\tools
pip download pyhwp==0.1b15 --no-deps --no-binary :all: -d .
tar -xzf pyhwp-0.1b15.tar.gz
cd C:\labex
pip freeze > requirements_lock.txt
```

(lxml·cryptography는 이미 설치돼 있으면 그대로 쓴다. 작업 공간 버전: lxml 6.1.3, cryptography 50.0.1)

## 2. 변환

```bat
cd C:\labex
python scripts\03_convert_all.py data\raw data\converted tools\pyhwp-0.1b15\src
```

- 입력: `data\raw\{복무,여비,인사}\*.hwp|*.pdf` (`_제외` 폴더는 읽지 않음)
- 출력: `data\converted\{주제}\{파일명}.md`, `convert_log.json`

## 3. 조항 분할

```bat
python scripts\04_split_clauses.py data\converted data\raw\manifest_draft_v2.csv data\corpus D
```

- 네 번째 인자는 문서 ID 접두어(본 평가셋 `D`, 템플릿 선택용 `P`). manifest에서 `용도=excluded`인 파일은 건너뛴다.
- 10/13 저녁 기준 결과: 단위 1,513개(문항 대상 서술문 404·조항형 864·표 99), 중복 ID 0.

- 출력: `data\corpus\documents.jsonl`(규정 30개), `data\corpus\clauses.jsonl`
- 단위: 조(긴 조는 항 묶음 `-H01-03`, 더 길면 호 경계 `-P01`), 별표 `-T01`(큰 표는 머리글 반복 행 묶음 `-R01`)
- 주요 필드: `clause_id, label, doc_id, 기관, 주제, 규정명, 원본형식, 조번호, 조의, 조제목, 항, 형식(서술문/조항형/표), has_table, 참조, qa_eligible, text(모델 입력용, 개정 주석 제거), text_raw(원문), chars`

## 4. 알려진 한계 (결정 기록 ㉛·㉞)

- 공백이 글자로 저장되지 않은 PDF 9개는 글자 간격으로 띄어쓰기를 복원했고, 줄 끝 띄어쓰기는 추정 규칙이라 "이라한다"처럼 붙는 곳이 일부 남는다.
- 표의 한 행이 아주 긴 경우(징계양정 기준표 등)는 더 나누지 못해 한 단위가 3,700자까지 된다. 오라클 문맥을 만들 때 8K 상한을 넘지 않는지 `input_tokens`로 확인한다.
- PDF에서 나온 표는 검수 때 원본과 대조한다.

## 5. 템플릿 선택용 (결정 ⑯·㊳·㊵)

원본은 `data\raw\템플릿용\`에 주제 폴더 없이 들어 있다. 03_convert_all은 주제 폴더를 읽으므로 한 번 나눠 둔다.

```bat
cd C:\labex\data\raw\템플릿용
mkdir 복무 여비 인사
move "복무 규정(2025년도 09월 19일 개정).hwp" 복무\
move "직원복무규정(2026년 7월 14일 개정).hwp" 복무\
move "여비 규정(2023년도 07월 05일 개정).hwp" 여비\
move "여비규정(2023년도 10월 개정).hwp" 여비\
move "인사 규정(2025년도 12월 23일 개정).hwp" 인사\
move "인사규정(2026년 9월 17일 개정).hwp" 인사\
cd C:\labex
python scripts\03_convert_all.py data\raw\템플릿용 data\converted_pilot tools\pyhwp-0.1b15\src
python scripts\04_split_clauses.py data\converted_pilot data\raw\템플릿용\manifest_pilot.csv data\corpus_pilot P
python scripts\06_pilot_items.py data\corpus_pilot data\evalset_pilot_tmp
```

- 직원복무규정(여수광양항만공사)은 조 번호가 한글 자동 번호라 변환 시 번호가 빠져 manifest에서 `excluded`.
- 06의 출력(`pilot30_draft.jsonl`, `CF_clauses_pilot.jsonl`)은 `data\evalset\`, `data\counterfactual\`에 이미 저장돼 있다. 다시 만들면 같은지 비교만 한다.

## 6. 검색 인덱스와 오라클 문맥 (결정 ㉞·㊲·㊶, 10/13 추가)

GPU(BGE-M3)를 쓰므로 **llama.cpp 작업과 동시에 돌리지 않는다.** BGE-M3 fp16은 VRAM 1~2GB 수준(어림, 05가 실측을 `index_meta.json`에 기록).

```bat
conda activate ragex
pip install kiwipiepy==0.24.0
:: rank-bm25 0.2.2, sentence-transformers 6.1.0은 이미 설치돼 있음
pip freeze > requirements_lock.txt

:: (1) 인덱스: 본 평가셋용(main, D 문서만)과 템플릿 선택용(pilot, D+P 문서)
python scripts\05_build_index.py --corpus data\corpus --out data\index\main
:: main의 index_meta.json에 적힌 dense.revision(sha)을 pilot에도 그대로 넘긴다
python scripts\05_build_index.py --corpus data\corpus data\corpus_pilot --out data\index\pilot --model-rev <sha>

:: (2) 템플릿 선택용 문맥 (검수 확정본 pilot30.jsonl이 생긴 뒤)
python scripts\08_build_contexts.py --items data\evalset\pilot30.jsonl --index data\index\pilot ^
    --corpus data\corpus data\corpus_pilot --cf data\counterfactual\CF_clauses_pilot.jsonl ^
    --cf-rules configs\cf_exclusion_pilot.json --k 10 --out data\contexts\pilot_k{k}.jsonl

:: (3) 본 평가셋 문맥 (items_ko.jsonl 확정 후)
python scripts\08_build_contexts.py --items data\evalset\items_ko.jsonl --index data\index\main ^
    --corpus data\corpus --cf data\counterfactual\CF_clauses.jsonl --k 3 5 10 --out data\contexts\ko_k{k}.jsonl
```

- `--corpus`는 05에 준 것과 **같은 경로 문자열**로 준다(인덱스를 만든 때의 clauses.jsonl과 같은지 sha256으로 확인).
- 검수 전 초안으로 미리 점검만 하려면 `--allow-draft`를 붙이고 출력 경로를 `data\contexts\_check\…`처럼 따로 둔다(확정 문맥 아님).
- 문맥은 한 번 만들면 고정: 출력이 이미 있으면 멈춘다(`--overwrite`로만 다시 생성).
- 출력: `{이름}_k{k}.jsonl`(문맥 한 줄: `context_id, item_id, k, doc_order, gold_position, seed, n_same_doc, distractors[RRF·dense·BM25 순위], docs_tokens{qwen3,exaone,gemma3}`), `{이름}_meta.json`(규칙, 인덱스 정보, 같은 문서 개수·정답 위치 분포, 토큰 통계, 반사실 검토 목록).
- `input_tokens`는 모델마다 템플릿 후보 T1~T4를 실제 채팅 템플릿(Qwen3는 `enable_thinking=False`)에 넣어 센 값 중 **최댓값**이다(후보별 값은 `input_tokens_by_template`). 토크나이저는 `C:\labex\models\{Qwen3-4B,EXAONE-3.5-2.4B,gemma-3-4b-it}` 원본 폴더에서 읽는다(`--models-dir`).
- **8K 상한 확인:** 한 문맥이라도 `input_tokens > --ctx-limit(8192) − --max-new-tokens`이면 문맥 파일을 쓰지 않고 멈추며 `{이름}_overlimit.json`에 초과 목록을 남긴다. 최대 생성 길이(결정 ⑤)가 아직 미정이므로 지금은 `--max-new-tokens` 없이 실행하고, 정해지면 같은 명령에 붙여 다시 확인한다(`--overwrite`).
- `--no-tokens`는 `--allow-draft` 점검용에서만 허용된다.
- 반사실 문항: 원래 값(숫자+단위)이 든 조항은 자동 제외. 단위가 표 머리글에만 있는 표는 `configs\cf_exclusion_*.json`(또는 문항의 `exclude_distractor_patterns`)의 정규식으로 제외. 실행 후 화면과 `_meta.json`의 `cf_review`에 원래 숫자가 표 칸에 남은 방해 문서가 나오면 규칙을 보태고 다시 만든다.
