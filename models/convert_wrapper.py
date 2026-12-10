# convert_wrapper.py — llama.cpp의 convert_hf_to_gguf.py를 그대로 실행하되, 두 가지만 보정한다.
#
# (1) 토크나이저 로드: EXAONE은 사용자 정의 코드(trust_remote_code)가 필요한데, Windows에서는
#     transformers가 실행 여부를 묻는 과정(SIGALRM)이 동작하지 않아 실패한다 → trust_remote_code=True를 넣어 준다.
#     (원격 코드는 download_models.py로 sha 고정해 받은 LG 공식 저장소의 것.) 그래도 실패하면 tokenizer.json 직접 로드.
#
# (2) EXAONE 정규화 epsilon 키 이름: 변환기가 config 로드에 실패하고 config.json으로 대체하면서
#     epsilon을 일반 LayerNorm용 키(exaone.attention.layer_norm_epsilon)로 기록한다.
#     그런데 llama.cpp 로더는 RMSNorm용 키(exaone.attention.layer_norm_rms_epsilon)를 요구해 양자화가 실패한다.
#     EXAONE은 RMSNorm을 쓰므로 값(1e-5)은 그대로 두고 키 이름만 RMSNorm용으로 기록한다. 보정 시 화면에 표시한다.
#
# 사용법: python convert_wrapper.py <convert_hf_to_gguf.py 경로> <원래 convert 인자들...>
import os, runpy, sys
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast
import gguf

CONVERT = sys.argv[1]

# ---------- (1) 토크나이저 ----------
_orig_tok = AutoTokenizer.from_pretrained
_orig_cfg = AutoConfig.from_pretrained


def _tok(*args, **kwargs):
    kwargs.setdefault("trust_remote_code", True)
    try:
        tok = _orig_tok(*args, **kwargs)
        print(f"[wrapper] 토크나이저: AutoTokenizer ({type(tok).__name__})", flush=True)
        return tok
    except Exception as e:
        print(f"[wrapper] AutoTokenizer 실패 → tokenizer.json 직접 로드로 대체 ({type(e).__name__})", flush=True)
        kwargs.pop("trust_remote_code", None)
        tok = PreTrainedTokenizerFast.from_pretrained(*args, **kwargs)
        print("[wrapper] 토크나이저: PreTrainedTokenizerFast (대체 경로)", flush=True)
        return tok


def _cfg(*args, **kwargs):
    kwargs.setdefault("trust_remote_code", True)
    return _orig_cfg(*args, **kwargs)


AutoTokenizer.from_pretrained = _tok
AutoConfig.from_pretrained = _cfg

# ---------- (2) EXAONE epsilon 키 ----------
_orig_add_ln_eps = gguf.GGUFWriter.add_layer_norm_eps


def _add_ln_eps(self, value):
    if getattr(self, "arch", None) == "exaone":
        rms_key = f"{self.arch}.attention.layer_norm_rms_epsilon"
        already = any(rms_key in kv for kv in getattr(self, "kv_data", []) if isinstance(kv, dict))
        if not already:
            print(f"[wrapper] EXAONE: epsilon {value}을 RMSNorm 키({rms_key})로 기록", flush=True)
            self.add_layer_norm_rms_eps(value)
        return
    return _orig_add_ln_eps(self, value)


gguf.GGUFWriter.add_layer_norm_eps = _add_ln_eps

# ---------- 원래 변환 스크립트 실행 ----------
sys.argv = [CONVERT] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(os.path.abspath(CONVERT)))   # convert 스크립트 옆의 conversion 패키지를 찾도록
runpy.run_path(CONVERT, run_name="__main__")
