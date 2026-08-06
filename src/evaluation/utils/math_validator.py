"""
Cross-Model Cognitive Archaeology: Analyzing Reasoning Divergence Across LLMs

This framework feeds identical prompts to multiple models and captures their
complete reasoning traces, building a "decision tree of thought" showing where
models diverge in their reasoning approaches.

Key Features:
1. Consistent prompting across all models
2. Complete reasoning trace extraction (step-by-step thinking)
3. Answer extraction tailored to task type
4. Divergence point detection
5. Comprehensive logging for future ablation studies
"""

import os
import torch
import json
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
from tqdm import tqdm
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class ModelResponse:
    """Single model's response to one prompt"""
    model_name: str
    sample_id: int
    question: str
    ground_truth: Any
    task_type: str
    dataset_name: str

    # Generation details
    prompt_used: str
    full_generation: str
    reasoning_trace: List[str]  # Step-by-step reasoning extracted
    extracted_answer: Any
    is_correct: bool

    # Metadata
    generation_time: float
    num_reasoning_steps: int
    timestamp: str

    # Token-level details
    input_tokens: int
    output_tokens: int
    is_truncated: bool = False


@dataclass
class DivergencePoint:
    """A point where models' reasoning paths split"""
    sample_id: int
    question: str
    step_number: int
    step_description: str

    # Which models took which path
    path_a_models: List[str]
    path_b_models: List[str]
    path_a_reasoning: str
    path_b_reasoning: str

    # Downstream effects
    path_a_correct_count: int
    path_b_correct_count: int
    divergence_significance: float  # How different the paths are


# ============================================================================
# ANSWER VALIDATORS (From your emergence code)
# ============================================================================
def symbolic_equal(pred: str, gt: str) -> bool:
    """
    Check symbolic equivalence without math_verify.
    Handles: fractions, polynomials, sqrt expressions, ordered pairs, dollar amounts.
    """
    import re

    def normalize(s: str) -> str:
        s = str(s).strip()
        s = s.replace('\\$', '').replace('$', '').replace(',', '').strip()

        # FIX 1: \dfrac → \frac (18 cases)
        s = s.replace('\\dfrac', '\\frac')

        # FIX 2: \text{Sunday} → Sunday, \text{(E)} → E (3 cases)
        s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
        s = re.sub(r'[()]', '', s)  # strip parens left by \text{(E)}

        # FIX 3: shorthand \frac1{2x} → \frac{1}{2x} (1 case)
        s = re.sub(r'\\frac(\d)\{', r'\\frac{\1}{', s)

        # FIX 4: space frac \frac 9{20} → \frac{9}{20} (1 case)
        s = re.sub(r'\\frac\s+(\d+)\{', r'\\frac{\1}{', s)

        # FIX 5: \sin 3x → \sin(3x) (1 case)
        s = re.sub(r'\\sin\s+(\S+)', r'\\sin(\1)', s)

        # FIX 6: 25^\circ → 25 (1 case — degree symbol)
        s = re.sub(r'\^\{?\\circ\}?', '', s)

        # FIX 7: 5\text{ inches} already handled by FIX 2, but also strip units
        # after text removal: "5 inches" → try numeric path downstream

        # existing normalizations
        s = re.sub(r'\s+', '', s)
        s = re.sub(r'\\frac\{([^}]+)\}\{([^}]+)\}', r'(\1)/(\2)', s)
        s = re.sub(r'\\sqrt\{([^}]+)\}', r'sqrt(\1)', s)
        s = re.sub(r'\\(left|right)', '', s)
        s = s.replace('\\cdot', '*')
        return s.lower()

    pred_n = normalize(pred)
    gt_n   = normalize(gt)

    # 1. Direct string match after normalization
    if pred_n == gt_n:
        return True

    def try_numeric(s: str):
        # FIX 8: mixed number 1\frac{12}{13} → 25/13 (1 case)
        mixed = re.match(r'^(-?\d+)\((-?\d+(?:\.\d+)?)\)/\((-?\d+(?:\.\d+)?)\)$', s)
        if mixed:
            w, n, d = float(mixed.group(1)), float(mixed.group(2)), float(mixed.group(3))
            return w + n / d

        # existing frac pattern
        frac = re.match(r'^\((-?\d+(?:\.\d+)?)\)/\((-?\d+(?:\.\d+)?)\)$', s)
        if frac:
            a, b = float(frac.group(1)), float(frac.group(2))
            return a / b if b != 0 else None
        try:
            return float(s)
        except:
            return None

    pred_val = try_numeric(pred_n)
    gt_val   = try_numeric(gt_n)

    if pred_val is not None and gt_val is not None:
        return abs(pred_val - gt_val) <= 1e-6

    # 3. Sympy fallback (sympy ships with PyTorch environments)
    try:
        import sympy
        from sympy.parsing.latex import parse_latex

        pred_expr = parse_latex(str(pred).strip())
        gt_expr   = parse_latex(str(gt).strip())
        diff = sympy.simplify(pred_expr - gt_expr)
        return diff == 0
    except Exception:
        pass

    return False
class MathValidator:
    def __init__(self, debug=False):
        self.debug = debug
        self.validator = Validator(debug=debug)

    def extract_answer(self, text, ground_truth=None):
        # STEP 1: extract_boxed ALWAYS first — most reliable signal
        boxed = self.validator.extract_boxed(text)
        
        if boxed is not None:
            # Try numeric parse (handles "20", "5", "314", etc.)
            try:
                clean = boxed.replace('\\$', '').replace('$', '') \
                    .replace(',', '')  \
                    .replace('\\!', '') \
                    .replace('\\,', '') \
                    .replace('\\;', '') \
                    .replace('\\:', '') \
                    .strip()
                return float(clean)
            except (ValueError, TypeError):
                # Return raw string for symbolic answers:
                # "\frac{7}{8}", "-x^7-2x^5+x^2", "(1, 3)", "16+12\sqrt{2}"
                return boxed

        # STEP 2: numeric fallback only when NO \boxed{} found at all
        _, extracted = self.validator._numeric_match(
            output=text,
            ground_truth=999999,
            tolerance=0.01,
        )
        return extracted  # float or None

    def validate(self, predicted, ground_truth, tolerance=0.01):
        if predicted is None or ground_truth is None:
            return False

        # AFTER:
        def clean(x):
            s = str(x).strip()
            s = s.replace('\\$', '').replace('$', '')
            s = s.replace('\\!', '').replace('\\,', '').replace('\\;', '').replace('\\:', '')
            s = s.replace(',', '')
            return s.strip()

        pred_clean = clean(predicted)
        gt_clean   = clean(ground_truth)

        # Path 1: numeric (covers \$20→20, "5"→5.0, etc.)
        try:
            return abs(float(pred_clean) - float(gt_clean)) <= tolerance
        except (ValueError, TypeError):
            pass

        # Path 2: normalized string match
        # handles \frac{7}{8}, -x^7-2x^5+x^2, (1,3), 16+12\sqrt{2}
        return symbolic_equal(pred_clean, gt_clean)
class ReasoningValidator:
    """Extract and validate reasoning tasks (BoolQ, etc.) - Using RobustValidator"""

    def __init__(self, debug=False):
        self.debug = debug
        self.validator = Validator(debug=debug)

    def extract_answer(self, text: str) -> Optional[bool]:
        """Extract yes/no answer using robust validator"""
        # Try yes first
        is_yes, extracted = self.validator._contains_match(
            output=text,
            ground_truth="yes",
            tolerance=0
        )

        if self.debug:
            print(f"[ReasoningValidator] Tried 'yes': is_yes={is_yes}, extracted={extracted}")

        # FIXED: Check extracted value, not is_yes boolean
        if extracted == "yes":
            return True

        # Try no
        is_no, extracted = self.validator._contains_match(
            output=text,
            ground_truth="no",
            tolerance=0
        )

        if self.debug:
            print(f"[ReasoningValidator] Tried 'no': is_no={is_no}, extracted={extracted}")

        # FIXED: Check extracted value, not is_no boolean
        if extracted == "no":
            return False

        if self.debug:
            print(f"[ReasoningValidator] FAILED to extract yes/no")

        return None

    def validate(self, predicted: Optional[bool], ground_truth: bool) -> bool:
        """Check if prediction matches ground truth"""
        return predicted == ground_truth


class MultipleChoiceValidator:
    """Extract and validate multiple choice answers - Using RobustValidator"""

    def __init__(self, debug=False):
        self.debug = debug
        self.validator = Validator(debug=debug)

    def extract_answer(self, text: str, task_name: str = None) -> Optional[str]:
        """Extract choice using robust validator"""
        # Try all possible choices
        for choice in ['a', 'b', 'c', 'd', 'e']:
            is_match, extracted = self.validator._multiple_choice_match(
                output=text,
                ground_truth=choice,
                tolerance=0,
                task_name=task_name
            )
            if extracted:
                return extracted
        return None

    def validate(self, predicted: Optional[str], ground_truth: Any) -> bool:
        """Check if prediction matches ground truth"""
        if predicted is None:
            return False

        gt_str = str(ground_truth).strip().lower()
        pred_str = str(predicted).strip().lower()

        # Direct match
        if gt_str == pred_str:
            return True

        # Try letter matching
        if len(gt_str) == 1 and len(pred_str) == 1:
            return gt_str == pred_str

        return False


# ============================================================================
# REASONING TRACE EXTRACTOR
# ============================================================================

class ReasoningTraceExtractor:
    """Extract step-by-step reasoning from model outputs"""

    def __init__(self, debug=False):
        self.debug = debug

    def extract_steps(self, text: str, task_type: str = "math") -> List[str]:
        """
        Extract reasoning steps from generated text.
        Returns list of reasoning steps.
        """
        steps = []

        # Strategy 1: Look for explicit step markers
        step_patterns = [
            r'Step\s+\d+[:\-]\s*(.+?)(?=Step\s+\d+|$)',
            r'\d+[\.:\)]\s*(.+?)(?=\d+[\.:\)]|$)',
            r'First[,\s]+(.+?)(?=Second|Next|Then|Finally|$)',
            r'(?:Next|Then)[,\s]+(.+?)(?=Next|Then|Finally|$)',
        ]

        for pattern in step_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
            if matches:
                steps = [m.strip() for m in matches if m.strip()]
                if len(steps) >= 2:  # Found at least 2 steps
                    return steps

        # Strategy 2: Split by sentences and identify reasoning sentences
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]

        reasoning_indicators = [
            'calculate', 'compute', 'find', 'determine', 'solve',
            'first', 'then', 'next', 'after', 'finally',
            'so', 'therefore', 'thus', 'hence',
            'multiply', 'divide', 'add', 'subtract',
            'let', "let's", 'we need', 'we can', 'we have'
        ]

        for sentence in sentences:
            if any(indicator in sentence.lower() for indicator in reasoning_indicators):
                steps.append(sentence)

        # Strategy 3: Fallback - just split into sentences
        if len(steps) < 2:
            steps = sentences[:10]  # Take first 10 sentences

        return steps

