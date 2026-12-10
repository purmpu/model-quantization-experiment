import sys, importlib, importlib.metadata as md

print("python   ", sys.version.split()[0])
print("prefix   ", sys.prefix)

# (import 이름, 배포 이름)
pkgs = [
    ("torch", "torch"), ("gguf", "gguf"), ("transformers", "transformers"),
    ("huggingface_hub", "huggingface_hub"), ("safetensors", "safetensors"),
    ("sentencepiece", "sentencepiece"), ("google.protobuf", "protobuf"),
    ("sentence_transformers", "sentence-transformers"), ("rank_bm25", "rank-bm25"),
    ("openai", "openai"), ("yaml", "pyyaml"), ("tqdm", "tqdm"),
    ("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"),
    ("statsmodels", "statsmodels"), ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"), ("seaborn", "seaborn"),
]
for imp, dist in pkgs:
    try:
        importlib.import_module(imp)
        print(f"{dist:22s} {md.version(dist)}")
    except Exception as e:
        print(f"{dist:22s} FAIL  {type(e).__name__}: {e}")

import torch, gguf
print("torch cuda", torch.version.cuda, "| available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu      ", p.name, f"{p.total_memory/1024**3:.1f} GB", f"sm_{p.major}{p.minor}")
    x = torch.randn(2048, 2048, device="cuda")
    torch.cuda.synchronize(); print("matmul    ok", tuple((x @ x).shape))
print("gguf path", gguf.__file__)