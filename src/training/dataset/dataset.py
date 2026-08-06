
from datasets import Dataset, load_dataset
from numpy.random import random
from transformers import AutoTokenizer

from src.training.utils.common import extract_gsm8k_answer
from src.training.prompt.prompt import PROMPT_TEMPLATE
from src.training.utils.config import CONFIG
from src.training.utils.common import extract_boxed

def load_gsm8k_train(n):
    print(f"📚 Loading GSM8K train ({n} samples)...")
    ds = load_dataset("openai/gsm8k", "main", split="train")
    if n < len(ds):
        ds = ds.select(range(n))
    out = []
    for i, item in enumerate(ds):
        gt = extract_gsm8k_answer(item["answer"])
        if gt:
            out.append({
                "prompt": PROMPT_TEMPLATE.format(question=item["question"].strip()),
                "answer": gt, "dataset": "gsm8k", "uid": f"gsm8k_train_{i}",
            })
    print(f"✅ {len(out)} GSM8K examples")
    return out


def load_math_train(n):
    print(f"📚 Loading MATH train ({n} samples)...")
    candidates = [
        ("DigitalLearningGmbH/MATH-lighteval", None, "train"),
        ("lighteval/MATH", "all", "train"),
        ("hendrycks/competition_math", None, "train"),
    ]
    ds = None
    for name, config, split in candidates:
        try:
            ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
            print(f"   Loaded from {name}")
            break
        except Exception as e:
            print(f"   {name} failed: {str(e)[:80]}")
            continue
    if ds is None:
        print("⚠️  MATH unavailable — proceeding with GSM8K only")
        return []
    if n < len(ds):
        ds = ds.shuffle(seed=CONFIG["seed"]).select(range(n))
    out = []
    n_filtered_mc = 0
    for i, item in enumerate(ds):
        question = item.get("problem") or item.get("question") or ""
        solution = item.get("solution") or item.get("answer") or ""
        gt = extract_boxed(solution)
        if not gt:
            continue
        # Filter multiple-choice MATH problems whose options aren't in the prompt
        if len(gt) == 1 and gt.upper() in "ABCDE":
            n_filtered_mc += 1
            continue
        out.append({
            "prompt": PROMPT_TEMPLATE.format(question=question.strip()),
            "answer": gt, "dataset": "math", "uid": f"math_train_{i}",
        })
    print(f"   Filtered {n_filtered_mc} multiple-choice MATH problems")
    print(f"✅ {len(out)} MATH examples")
    return out


def build_dataset() -> tuple[Dataset, dict]:
    """
    Build and return the shared training dataset used by all reward runs.

    Returns:
        TRAIN_DATASET : HuggingFace Dataset with columns [prompt, answer, dataset, uid]
        DATASET_INFO  : dict with counts and metadata for logging
    """
    print("\n" + "=" * 80)
    print("BUILDING SHARED DATASET (used by all reward runs)")
    print("=" * 80)

    examples = (
        load_gsm8k_train(CONFIG["n_gsm8k_train"]) +
        load_math_train(CONFIG["n_math_train"])
    )
    random.Random(CONFIG["seed"]).shuffle(examples)

    dataset_info = {
        "n_total": len(examples),
        "n_gsm8k": sum(1 for e in examples if e["dataset"] == "gsm8k"),
        "n_math":  sum(1 for e in examples if e["dataset"] == "math"),
        "shuffled_seed": CONFIG["seed"],
        "first_5_uids": [e["uid"] for e in examples[:5]],
        "first_prompt_preview": examples[0]["prompt"][:200] if examples else "",
    }
    print(f"✅ Total: {dataset_info['n_total']} "
          f"(gsm8k: {dataset_info['n_gsm8k']}, math: {dataset_info['n_math']})")

    train_dataset = Dataset.from_list(examples)

    # Truncate prompts to max_prompt_length tokens
    tok = AutoTokenizer.from_pretrained(CONFIG["base_model"])
    train_dataset = train_dataset.map(
        lambda x: {"prompt": tok.decode(
            tok.encode(x["prompt"], add_special_tokens=False)[:CONFIG["max_prompt_length"]],
            skip_special_tokens=True
        )}
    )
    print(f"✅ Prompts truncated to {CONFIG['max_prompt_length']} tokens")

    return train_dataset, dataset_info