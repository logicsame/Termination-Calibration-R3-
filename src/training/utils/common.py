from huggingface_hub import HfApi, snapshot_download
from sympy import re

from src.training.utils.validator import Validator
from transformers import AutoTokenizer, TrainerCallback
from src.training.utils.config import CONFIG
_VALIDATOR = Validator(debug=False)
try:
    from math_verify import parse, verify  # type: ignore
    HAS_MATH_VERIFY = True
except ImportError:
    HAS_MATH_VERIFY = False
    print("⚠️  math_verify not installed — using regex/numeric fallback only")
    
    
def extract_boxed(text: str) -> str:
    """Extract content of last \\boxed{...} (handles nested braces)."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
            out.append(c)
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
            out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out).strip()

def extract_predicted_answer(completion: str) -> str:
    boxed = extract_boxed(completion)  # ← ADD THESE 2 LINES
    if boxed:
        return boxed
    _, extracted = _VALIDATOR._numeric_match(
        output=completion,
        ground_truth=999999,
        tolerance=0.01
    )
    return str(extracted) if extracted is not None else ""

def verify_answer(predicted: str, ground_truth: str) -> bool:
    if not predicted or not ground_truth:
        return False
    try:
        p = float(str(predicted).replace(',', ''))
        t = float(str(ground_truth).replace(',', ''))
        if abs(p - t) <= 0.01:
            return True
    except:
        pass
    if HAS_MATH_VERIFY:         
        try:
            return bool(verify(parse(predicted), parse(ground_truth)))
        except:
            pass
    return str(predicted).strip() == str(ground_truth).strip()
def count_tokens(text: str) -> int:
    return len(get_len_tokenizer().encode(text, add_special_tokens=False))

_LEN_TOK = None
def get_len_tokenizer():
    global _LEN_TOK
    if _LEN_TOK is None:
        _LEN_TOK = AutoTokenizer.from_pretrained(CONFIG["base_model"])
    return _LEN_TOK

def extract_boxed(text: str) -> str:
    """Extract content of last \\boxed{...} (handles nested braces)."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
            out.append(c)
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
            out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out).strip()

def extract_gsm8k_answer(solution: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", solution)
    return m.group(1).replace(",", "").strip() if m else ""

import os
from huggingface_hub import HfApi, snapshot_download, login

def hf_login():
    """Call once at startup."""
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise EnvironmentError("HF_TOKEN not set.")
    login(token=token)
    print("✅ HuggingFace login successful")


def push_checkpoint_to_hf(checkpoint_path: str, reward_type: str, step: int) -> str:
    username = os.environ.get("HF_USERNAME", "")
    if not username:
        raise EnvironmentError("HF_USERNAME not set.")
    
    repo_id = f"{username}/paper2-{reward_type.lower()}-step{step}"
    api = HfApi()
    api.create_repo(repo_id=repo_id, private=False, exist_ok=True)
    print(f"📤 Uploading to {repo_id}...")
    api.upload_folder(
        folder_path=checkpoint_path,
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"✅ Done: https://huggingface.co/{repo_id}")
    return repo_id


def download_checkpoint_from_hf(repo_id: str, local_path: str) -> str:
    print(f"📥 Downloading {repo_id}...")
    path = snapshot_download(repo_id=repo_id, local_dir=local_path)
    print(f"✅ Downloaded to: {path}")
    return path