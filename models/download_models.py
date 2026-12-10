# download_models.py — 모델 3종의 현재 버전(sha)을 기록하고, 정확히 그 버전으로 다운로드
# 사용법: C:\labex\models 에서  python download_models.py
from huggingface_hub import model_info, snapshot_download

REPOS = {
    "Qwen/Qwen3-4B": "Qwen3-4B",
    "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct": "EXAONE-3.5-2.4B",
    "google/gemma-3-4b-it": "gemma-3-4b-it",  # 웹에서 약관 동의 + hf auth login 필요
}

with open("revisions.txt", "a", encoding="utf-8") as f:
    for repo, folder in REPOS.items():
        sha = model_info(repo).sha            # 지금 시점의 버전 번호
        f.write(f"{repo} {sha}\n"); f.flush()  # 논문·설정 파일용 기록
        print(f"[받는 중] {repo} @ {sha}")
        snapshot_download(repo, revision=sha, local_dir=folder)  # 그 버전으로 고정해서 받기
        print(f"[완료] {folder}")
