from typing import List, Dict, Any, Tuple

from dataset import load_dataset
import re
import numpy as np
from src.evaluation.utils.math_validator import Validator


# ============================================================================
# DATASET LOADER
# ============================================================================

def load_gsm8k(num_samples: int = 50, split: str = "test") -> Tuple[List[Dict], str]:
    """Load GSM8K dataset"""
    print(f"📚 Loading GSM8K ({split} split, {num_samples} samples)...")

    dataset = load_dataset("openai/gsm8k", "main", split=split)
    samples = []

    for idx, item in enumerate(dataset.select(range(min(num_samples, len(dataset))))):
        question = item['question']
        answer_text = item['answer']

        # Extract numerical answer
        match = re.search(r'####\s*(\d+(?:,\d{3})*(?:\.\d+)?)', answer_text)
        if match:
            ground_truth = float(match.group(1).replace(',', ''))
            samples.append({
                'id': idx,
                'question': question,
                'ground_truth': ground_truth,
                'dataset': 'gsm8k'
            })

    print(f"✅ Loaded {len(samples)} samples from GSM8K")
    return samples, "math"

# ============================================================================
# DATASET LOADERS - ADD THESE
# ============================================================================


def load_gpqa(num_samples: int = 50, split: str = "train", seed: int = 42) -> Tuple[List[Dict], str]:
    """Load GPQA dataset - seed 42 ensures identical questions AND answer letters every run"""
    print(f"Loading GPQA ({split} split, {num_samples} samples)...")

    dataset = load_dataset("Idavidrein/gpqa", "gpqa_main", split=split)

    # Seed 1: same subset of questions every run
    # Split into physics and non-physics
    physics = dataset.filter(lambda x: x['High-level domain'] == 'Physics')
    non_physics = dataset.filter(lambda x: x['High-level domain'] != 'Physics')

    print(f"   → Physics samples: {len(physics)}")
    print(f"   → Non-physics samples available: {len(non_physics)}")

    # Reproducibly shuffle non-physics and take only what's needed to reach num_samples
    non_physics = non_physics.shuffle(seed=seed)
    remaining = max(0, num_samples - len(physics))
    non_physics = non_physics.select(range(min(remaining, len(non_physics))))

    # Combine and shuffle together (reproducible)
    from datasets import concatenate_datasets
    dataset = concatenate_datasets([physics, non_physics])
    print(f"   → Final dataset: {len(dataset)} samples ({len(physics)} physics + {len(non_physics)} others)")

    # Seed 2: same answer letter positions every run (numpy already imported)
    rng = np.random.default_rng(seed)

    samples = []
    for idx, item in enumerate(dataset):
        choices = [
            item['Correct Answer'],
            item['Incorrect Answer 1'],
            item['Incorrect Answer 2'],
            item['Incorrect Answer 3']
        ]

        # Deterministic shuffle via numpy
        shuffled_indices = rng.permutation(len(choices))
        choices = [choices[i] for i in shuffled_indices]

        correct_idx = choices.index(item['Correct Answer'])
        answer_letter = chr(65 + correct_idx).lower()

        formatted_question = f"{item['Question']}\n"
        for i, choice in enumerate(choices):
            formatted_question += f"{chr(65 + i)}) {choice}\n"

        samples.append({
            'id': idx,
            'question': formatted_question,
            'ground_truth': answer_letter,
            'dataset': 'gpqa'
        })

    print(f"✅ Loaded {len(samples)} samples from GPQA")
    return samples, "multiple_choice"


def load_arc_challenge(num_samples: int = 300, split: str = "test", seed: int = 42) -> Tuple[List[Dict], str]:
    """Load ARC-Challenge — all 4 options shown to model (not separation mode)"""
    print(f"📚 Loading ARC-Challenge ({split} split, {num_samples} samples)...")

    dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    dataset = dataset.shuffle(seed=seed)
    dataset = dataset.select(range(min(num_samples, len(dataset))))

    samples = []
    for idx, item in enumerate(dataset):
        # Format question with ALL choices visible — this is the "options" setup
        choices_text = item['choices']['text']
        choices_label = item['choices']['label']  # ['A','B','C','D']

        formatted_question = item['question'] + "\n"
        for label, text in zip(choices_label, choices_text):
            formatted_question += f"{label}) {text}\n"

        # Ground truth is the answer key — normalize to lowercase letter
        ground_truth = item['answerKey'].strip().lower()

        # Some ARC questions use numeric keys (1,2,3,4) — convert to letters
        num_to_letter = {'1': 'a', '2': 'b', '3': 'c', '4': 'd', '5': 'e'}
        if ground_truth in num_to_letter:
            ground_truth = num_to_letter[ground_truth]

        samples.append({
            'id': idx,
            'question': formatted_question,
            'ground_truth': ground_truth,
            'dataset': 'arc_challenge',
            'task_name': 'arc_challenge',  # used by _multiple_choice_match convention
        })

    print(f"✅ Loaded {len(samples)} samples from ARC-Challenge")
    return samples, "multiple_choice"

def load_aime(num_samples: int = 90, split: str = "train", seed: int = 42) -> Tuple[List[Dict], str]:
    """
    Load AIME (American Invitational Mathematics Examination) dataset.
    
    AIME problems have integer answers in [0, 999]. Reusing seed=42 ensures
    the same subset of problems is selected on every run — paired comparison
    safe across models.
    
    Default source: AI-MO/aimo-validation-aime (~90 problems, AIME 2022-2024).
    Fallbacks: Maxwell-Jia/AIME_2024 (30 problems, single year).
    """
    print(f"📚 Loading AIME ({num_samples} samples, seed={seed})...")
    
    candidates = [
        ("AI-MO/aimo-validation-aime", None, "train"),
        ("Maxwell-Jia/AIME_2024", None, "train"),
        ("HuggingFaceH4/aime_2024", None, "train"),
    ]
    
    ds = None
    source_used = None
    for name, config, default_split in candidates:
        try:
            actual_split = split if split != "train" else default_split
            ds = load_dataset(name, config, split=actual_split) if config else load_dataset(name, split=actual_split)
            source_used = name
            print(f"   Loaded from {name}")
            break
        except Exception as e:
            print(f"   {name} failed: {str(e)[:80]}")
            continue
    
    if ds is None:
        print("⚠️  AIME unavailable from all sources")
        return [], "math"
    
    # Deterministic subset selection — same questions every run with same seed
    ds = ds.shuffle(seed=seed)
    if num_samples < len(ds):
        ds = ds.select(range(num_samples))
    
    samples = []
    n_skipped = 0
    
    for idx, item in enumerate(ds):
        # Field names vary across sources — try common ones in order
        question = (
            item.get("Problem") or item.get("problem") or
            item.get("question") or item.get("Question") or ""
        )
        # Answer field — AIME answers are integers 0-999
        answer_raw = (
            item.get("Answer") or item.get("answer") or
            item.get("solution") or item.get("Solution") or ""
        )
        
        if not question or answer_raw == "":
            n_skipped += 1
            continue
        
        # Normalize answer to integer string
        # Handles: 42, "42", "042", "The answer is 42", "\boxed{42}"
        gt = str(answer_raw).strip()
        
        # If it's already a clean integer, keep it
        try:
            gt_int = int(float(gt))
            if 0 <= gt_int <= 999:
                gt = str(gt_int)
            else:
                # Out of AIME range — try to extract via boxed
                v = Validator()
                boxed = v.extract_boxed(str(answer_raw))
                if boxed:
                    try:
                        gt_int = int(float(boxed.strip()))
                        if 0 <= gt_int <= 999:
                            gt = str(gt_int)
                        else:
                            n_skipped += 1
                            continue
                    except (ValueError, TypeError):
                        n_skipped += 1
                        continue
                else:
                    n_skipped += 1
                    continue
        except (ValueError, TypeError):
            # Not a clean integer — extract from boxed if it's a solution string
            v = Validator()
            boxed = v.extract_boxed(str(answer_raw))
            if boxed:
                try:
                    gt_int = int(float(boxed.strip()))
                    if 0 <= gt_int <= 999:
                        gt = str(gt_int)
                    else:
                        n_skipped += 1
                        continue
                except (ValueError, TypeError):
                    n_skipped += 1
                    continue
            else:
                n_skipped += 1
                continue
        
        samples.append({
            'id': idx,
            'question': question.strip(),
            'ground_truth': gt,            # always a string-formatted integer 0-999
            'dataset': 'aime',
        })
    
    if n_skipped:
        print(f"   Skipped {n_skipped} samples (no parseable integer answer)")
    print(f"✅ Loaded {len(samples)} AIME problems from {source_used}")
    return samples, "math"

def load_math_test(num_samples, validator: Validator = None):
    if validator is None:
        validator = Validator()

    print(f"📚 Loading MATH test ({num_samples} samples)...")
    candidates = [
        ("DigitalLearningGmbH/MATH-lighteval", None, "test"),
        ("lighteval/MATH", "all", "test"),
        ("hendrycks/competition_math", None, "test"),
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
        return [], "math"   # ← also return tuple here

    if num_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(num_samples))

    out = []
    n_filtered_mc = 0
    for i, item in enumerate(ds):
        question = item.get("problem") or item.get("question") or ""
        solution = item.get("solution") or item.get("answer") or ""

        gt = validator.extract_boxed(solution)
        if not gt:
            continue
        if len(gt) == 1 and gt.upper() in "ABCDE":
            n_filtered_mc += 1
            continue

        out.append({
            'id': i,
            'question': question.strip(),
            'ground_truth': gt,
            'dataset': 'math_test',
        })

    print(f"   Filtered {n_filtered_mc} multiple-choice MATH problems")
    print(f"✅ {len(out)} MATH test examples")
    return out, "math"   # ← return tuple like all other loaders
