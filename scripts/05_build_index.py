# 05_build_index.py — 방해 문서 선택용 검색 인덱스 (2026-10-13, 결정 ㊶)
#   Dense: BGE-M3 (sentence-transformers, 정규화 임베딩, 내적=코사인)
#   Sparse: BM25Okapi (rank-bm25 0.2.2, k1=1.5, b=0.75 기본값) + Kiwi 형태소 토큰
#   결합(RRF k=60)은 08_build_contexts.py에서 질의마다 계산한다. 여기서는 상수만 index_meta.json에 기록.
#
# 사용 (PC, 콘다 ragex) — GPU를 쓰므로 llama.cpp 작업과 동시에 돌리지 않는다:
#   python scripts\05_build_index.py --corpus data\corpus --out data\index\main
#   python scripts\05_build_index.py --corpus data\corpus data\corpus_pilot --out data\index\pilot --model-rev <main의 sha>
#   (main: 본 평가셋 문맥용, D 문서만 / pilot: 템플릿 선택용 문맥, D+P 문서. 본 평가셋 문맥에 템플릿용 문서가 섞이지 않게 분리)
import argparse, json, os, pickle, sys, time, datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import load_clauses, write_jsonl, bm25_tokens, index_text, file_sha256, package_versions, KEEP_TAG_PREFIX

MODEL_ID = 'BAAI/bge-m3'
RRF_K = 60
BM25_K1, BM25_B = 1.5, 0.75

def get_model_path(rev):
    """BGE-M3를 받아(이미 있으면 캐시) 로컬 경로와 실제 커밋 sha를 돌려준다. ONNX 등 쓰지 않는 파일은 받지 않는다."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL_ID, revision=rev or 'main',
                             ignore_patterns=['onnx/*', '*.onnx', 'imgs/*', 'colbert_linear.pt', 'sparse_linear.pt', '*.md'])
    return path, os.path.basename(os.path.normpath(path))

def encode(model_path, texts, batch_size, device):
    from sentence_transformers import SentenceTransformer
    import torch
    m = SentenceTransformer(model_path, device=device)
    m.max_seq_length = 8192
    if device.startswith('cuda'):
        m.half()
    # 길이순으로 묶어 패딩 낭비를 줄이고, 원래 순서로 되돌린다
    order = np.argsort([-len(t) for t in texts], kind='stable')
    emb = m.encode([texts[i] for i in order], batch_size=batch_size, normalize_embeddings=True,
                   convert_to_numpy=True, show_progress_bar=True)
    out = np.empty_like(emb, dtype=np.float32)
    out[order] = emb.astype(np.float32)
    n_tok = [len(m.tokenizer(t, add_special_tokens=True)['input_ids']) for t in texts]
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.startswith('cuda') else None
    return out, n_tok, peak

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', nargs='+', required=True, help='clauses.jsonl이 든 폴더(여러 개 가능)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--model-rev', default=None, help='BGE-M3 커밋 sha. 비우면 main을 받아 sha를 기록')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()

    if os.path.exists(os.path.join(a.out, 'index_meta.json')) and not a.overwrite:
        sys.exit(f'{a.out}에 인덱스가 이미 있다. 다시 만들려면 --overwrite')
    os.makedirs(a.out, exist_ok=True)

    C = load_clauses(a.corpus)
    ids = sorted(C)                        # clause_id 정렬 순서 = 행렬 행 순서
    texts = [index_text(C[i]) for i in ids]
    print(f'조항 {len(ids)}개 (삭제 표시 조항 포함; 방해 문서 후보에서 빼는 것은 08에서)')

    # --- BM25 ---
    t0 = time.time()
    toks = [bm25_tokens(t) for t in texts]
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi(toks, k1=BM25_K1, b=BM25_B)
    with open(os.path.join(a.out, 'bm25.pkl'), 'wb') as f:
        pickle.dump(bm25, f, protocol=4)
    write_jsonl(os.path.join(a.out, 'bm25_tokens.jsonl'), [{'clause_id': i, 'tokens': t} for i, t in zip(ids, toks)])
    print(f'BM25 완료 {time.time()-t0:.1f}s, 평균 토큰 {np.mean([len(t) for t in toks]):.1f}, 빈 토큰 조항 {sum(not t for t in toks)}')

    # --- Dense ---
    t0 = time.time()
    model_path, sha = get_model_path(a.model_rev)
    if a.model_rev and a.model_rev != sha:
        sys.exit(f'요청한 리비전 {a.model_rev}와 받은 sha {sha}가 다르다')
    emb, n_tok, peak = encode(model_path, texts, a.batch_size, a.device)
    np.save(os.path.join(a.out, 'bge_m3_dense.npy'), emb)
    print(f'Dense 완료 {time.time()-t0:.1f}s, 차원 {emb.shape}, 최대 입력 토큰 {max(n_tok)}, GPU 최대 사용 {peak and round(peak)}MiB')
    over = [i for i, n in zip(ids, n_tok) if n > 8192]
    if over:
        print(f'경고: 8192토큰을 넘어 잘린 조항 {over}')

    with open(os.path.join(a.out, 'clause_ids.json'), 'w', encoding='utf-8') as f:
        json.dump(ids, f, ensure_ascii=False)

    meta = {
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'purpose': '오라클 문맥의 방해 문서 선택용 (답 찾기 아님)',
        'corpus': {os.path.normpath(d): file_sha256(os.path.join(d, 'clauses.jsonl')) for d in a.corpus},
        'n_clauses': len(ids),
        'index_text': 'clauses.jsonl의 text (개정 주석 제거본, 조 제목 포함). 기관명·규정명은 넣지 않음',
        'dense': {'model': MODEL_ID, 'revision': sha, 'normalize': True, 'max_seq_length': 8192,
                  'dtype': 'fp16' if a.device.startswith('cuda') else 'fp32', 'device': a.device,
                  'batch_size': a.batch_size, 'max_input_tokens': max(n_tok), 'n_truncated': len(over),
                  'gpu_peak_mib': peak and round(peak)},
        'bm25': {'impl': 'rank_bm25.BM25Okapi', 'k1': BM25_K1, 'b': BM25_B, 'epsilon': bm25.epsilon,
                 'tokenizer': 'kiwipiepy Kiwi() 기본 설정', 'keep_tags': list(KEEP_TAG_PREFIX),
                 'preprocess': '<br>·표 기호 → 공백, SN 쉼표 제거, SL 소문자'},
        'fusion': {'method': 'RRF', 'k': RRF_K, 'formula': 'sum_r 1/(k + rank_r), rank는 1부터',
                   'source': 'Cormack et al., SIGIR 2009'},
        'packages': package_versions(['kiwipiepy', 'kiwipiepy_model', 'rank-bm25', 'sentence-transformers',
                                      'transformers', 'torch', 'numpy', 'huggingface_hub']),
        'python': sys.version.split()[0],
        'script_sha256': file_sha256(os.path.abspath(__file__)),
    }
    with open(os.path.join(a.out, 'index_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print('저장:', a.out)

if __name__ == '__main__':
    main()
