


# %% [markdown]
# # Paper 2 — Phase 3: GRPO Training (Qwen2.5-7B-Base)
# # All 5 reward signals in one notebook session
#
# **What this trains:** the SAME base model (Qwen2.5-7B) under 5 different
# reward signals, producing 5 trained checkpoints. This is the causal
# experiment for Paper 2 — proving that a single design choice (the reward)
# is sufficient to flip the model between Marco-like (T4) and Skywork-like
# (T1) efficiency profiles.
#
# **Hardware:** Modal H200×4 (~115 GB used per GPU, comfortable on 141 GB).
#
# **Time:** ~3–5 hours per run × 5 rewards = ~15–25 hours total.
#
# **Output:** Five fully trained models + complete JSONL training logs +
# rollout dumps + reward state trajectories, all persisted to Modal volume.
#
# **Framework note:** Uses TRL's GRPOTrainer (HuggingFace). The MD spec
# named veRL (Yue et al.); the algorithm is identical, but TRL is
# notebook-friendly on Modal. Switch to veRL only if scaling beyond 7B.
#
# **R5 caveat:** R5 is a from-scratch implementation of the LASER-D *concept*
# (adaptive difficulty-aware length reward). For the published baseline
# comparison referenced in your MD spec, separately run the official code at
# https://github.com/hkust-nlp/Laser on the same base model and data; that
# becomes a 6th condition.

# %% [markdown]
# ## Cell 0 — Modal app (run as `modal run paper2_phase3_grpo_training.py`)
#
# If you're inside a Modal Jupyter session already (`modal launch jupyter
# --gpu H200:4 ...`), skip this cell and run cells 1+ directly. The function
# `train_all_rewards()` defined later will work in either context.

# %%
import os
import sys
from typing import Any
from typing import Any, Tuple, Optional

USE_MODAL_DEPLOY = os.environ.get("USE_MODAL_DEPLOY", "0") == "1"

if USE_MODAL_DEPLOY:
    import modal

    app = modal.App("paper2-grpo-all-rewards")

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "build-essential")
        .pip_install(
            "torch==2.5.1",
            "torchvision",
            "datasets"
            "torchaudio",
            "transformers==4.51.3",       # pinned — fixes PreTrainedConfig import error
            "trl==0.16.1",                # pinned — compatible with transformers 4.51.3
            "accelerate>=1.2.0",
            "deepspeed>=0.15.0",
            "datasets>=3.0.0",
            "vllm>=0.6.6",
            "math-verify>=0.5.2",
            "huggingface_hub>=0.27.0",
            "numpy<2.0",                  # numpy 2.x breaks many HF/torch deps
            "scipy",
            "pandas",
            "scikit-learn",
            "matplotlib",
            "seaborn",
            "tqdm",
            "safetensors",
            "einops",
            "hf_transfer",
            "protobuf",
            "sentencepiece",
            "bitsandbytes>=0.43.0",
        )
    )

    # Persistent volumes
    DATA_VOLUME = modal.Volume.from_name("paper2-data", create_if_missing=True)
    HF_CACHE_VOLUME = modal.Volume.from_name("hf-cache", create_if_missing=True)

    @app.function(
        image=image,
        gpu="H200:1",
        timeout=86400 * 2,  # 48 hours total budget for all 5 rewards
        volumes={
            "/mnt/data70": DATA_VOLUME,
            "/root/.cache/huggingface": HF_CACHE_VOLUME,
        },
        secrets=[modal.Secret.from_name("huggingface")],
    )
    def modal_entry(rewards_to_run: list = None):
        # Re-execute this script's training body
        os.environ["REWARDS_TO_RUN"] = ",".join(rewards_to_run or ["R1", "R2", "R3", "R4", "R5"])
        with open(__file__) as f:
            exec(f.read())

    @app.local_entrypoint()
    def main(rewards: str = "R1,R2,R3,R4,R5"):
        modal_entry.remote(rewards.split(","))

import re
import ast

class Validator:
    """
Research-grade answer extraction and validation system with multiple fallback strategies.

This class provides robust extraction of answers from verbose model outputs across
different task types (numeric, multiple choice, boolean, code). It handles the
challenge of extracting the actual answer when models produce lengthy reasoning
chains, explanations, or ambiguous outputs.

Core Philosophy:
    Models often embed answers within extensive reasoning chains. This validator
    uses a hierarchical strategy system to find and extract the intended answer,
    prioritizing explicit answer markers over implicit patterns.

Key Improvements over Basic Validation:
    1. Task-specific extraction strategies
    2. Comprehensive debugging and statistics tracking
    3. Handles verbose model outputs with reasoning chains
    4. Extracts final answers from multi-step reasoning
    5. Convention-aware multiple choice handling (0-based, 1-based, letter-based)

Supported Task Types:
    - exact_match: Direct string comparison
    - numeric: Numeric answer extraction with tolerance
    - contains: Substring matching (primarily for BoolQ yes/no)
    - multiple_choice: Letter/number choice extraction with normalization
    - code: Code block extraction with syntax validation

Numeric Extraction Strategies (Priority Order):
    1. "Final Answer: X" patterns (highest priority)
    2. LaTeX \\boxed{X} format
    3. Explicit markers ("answer is", "therefore")
    4. Last number in final sentences
    5. Last number in output (fallback, with position filtering)

Multiple Choice Extraction Strategies:
    1. Very short outputs (single character)
    2. Explicit answer patterns ("answer: A", "choice is B")
    3. Negation detection ("not A", "cannot be B")
    4. First sentence with context filtering (avoids false positives)
    5. Last occurrence in final 30% of output
    6. First occurrence (fallback)

Multiple Choice Conventions:
    - HellaSwag: 0-based indexing (0,1,2,3)
    - WinoGrande: 1-based indexing (1,2)
    - ARC-Easy, CommonsenseQA, OpenBookQA: Letter-based (a,b,c,d,e)
    - Auto-detection when task type unknown

Boolean (Yes/No) Strategies:
    1. Explicit patterns ("answer is yes/no")
    2. First occurrence (when both yes and no appear, takes first)
    3. Only yes or only no detection

Attributes:
    use_llm_fallback (bool): Whether to use LLM for extraction fallback (not implemented)
    debug (bool): Enable detailed debugging output for extraction process
    validators (Dict): Mapping of task types to validation functions
    extraction_stats (Dict): Statistics tracking successful/failed extractions by strategy

Methods:
    validate(output, ground_truth, task_type, tolerance, task_name):
        Main validation entry point

    _exact_match(output, ground_truth, tolerance):
        Direct string comparison after normalization

    _numeric_match(output, ground_truth, tolerance):
        Extract and validate numeric answers with multiple strategies

    _contains_match(output, ground_truth, tolerance):
        Substring matching with special yes/no handling

    _multiple_choice_match(output, ground_truth, tolerance, task_name):
        Extract multiple choice answers with convention-aware normalization

    _code_match(output, ground_truth, tolerance):
        Extract code blocks and validate syntax

    _track_strategy(strategy):
        Track which extraction strategy was successfully used

Return Format:
    All validation methods return: Tuple[bool, Optional[Any]]
    - bool: Whether the extracted answer matches ground truth
    - Optional[Any]: The extracted answer (None if extraction failed)

Debug Mode:
    When debug=True, prints detailed information:
    - Ground truth and output preview
    - Each strategy attempted
    - Matches found at each step
    - Selected answer and reasoning
    - Success/failure status with difference metrics

Statistics Tracking:
    extraction_stats tracks:
    - total: Total validation attempts
    - successful: Successful extractions
    - failed: Failed extractions
    - by_strategy: Count of successful uses per strategy

Example:
    >>> validator = RobustValidator(debug=True)
    >>>
    >>> # Numeric validation
    >>> is_correct, extracted = validator.validate(
    ...     output="Let me calculate: 5 + 3 = 8. Final Answer: 8",
    ...     ground_truth=8,
    ...     task_type='numeric',
    ...     tolerance=0.01
    ... )
    >>> print(f"Correct: {is_correct}, Extracted: {extracted}")

    >>> # Multiple choice validation
    >>> is_correct, extracted = validator.validate(
    ...     output="After analyzing all options, the answer is B.",
    ...     ground_truth='b',
    ...     task_type='multiple_choice',
    ...     task_name='commonsense_qa'
    ... )

    >>> # Check statistics
    >>> print(validator.extraction_stats)

Use Cases:
    - Evaluating LLM outputs on benchmark tasks
    - Extracting answers from chain-of-thought reasoning
    - Handling diverse output formats from different models
    - Research on answer extraction reliability
    - Building robust evaluation pipelines

Robustness Features:
    - Handles comma-separated numbers (e.g., "1,000")
    - Position-based filtering to avoid extraction from problem statement
    - Context-aware filtering to avoid false positives (e.g., "a process")
    - Negation detection to avoid extracting eliminated options
    - Fallback strategies when explicit markers are missing
    - Empty/short output handling
"""

    def __init__(self, use_llm_fallback: bool = False, debug: bool = False):  # ← FIXED: Added debug
        self.use_llm_fallback = use_llm_fallback
        self.debug = debug  # ← ADDED

        self.validators = {
            'exact_match': self._exact_match,
            'numeric': self._numeric_match,
            'contains': self._contains_match,
            'multiple_choice': self._multiple_choice_match,
            'code': self._code_match,
        }

        # ← ADDED: Track extraction statistics
        self.extraction_stats = {
            'total': 0,
            'successful': 0,
            'failed': 0,
            'by_strategy': {}
        }

    def _track_strategy(self, strategy: str):  # ← ADDED: Track which strategy was used
        """Track which extraction strategy was used"""
        if strategy not in self.extraction_stats['by_strategy']:
            self.extraction_stats['by_strategy'][strategy] = 0
        self.extraction_stats['by_strategy'][strategy] += 1

    def validate(self, output: str, ground_truth: Any, task_type: str = 'numeric',
                 tolerance: float = 0.01, task_name: str = None) -> Tuple[bool, Optional[str]]:
        """Validate output against ground truth"""
        if task_type not in self.validators:
            raise ValueError(f"Unknown validation type: {task_type}")

        # FIXED: Return the result directly (removed duplicate call)
        if task_type == 'multiple_choice':
            return self.validators[task_type](output, ground_truth, tolerance, task_name)
        else:
            return self.validators[task_type](output, ground_truth, tolerance)

    def _exact_match(self, output: str, ground_truth: Any, tolerance: float) -> Tuple[bool, str]:
        output_clean = output.strip().lower()
        gt_clean = str(ground_truth).strip().lower()
        return (output_clean == gt_clean, output_clean)

    def _numeric_match(self, output: str, ground_truth: Any, tolerance: float) -> Tuple[bool, Optional[float]]:
        """Extract and validate numeric answers"""

        # ADD THIS BLOCK FOR DETAILED DEBUG
        if self.debug:
            print(f"\n{'='*80}")
            print(f"[NUMERIC VALIDATOR DEBUG - DETAILED]")
            print(f"{'='*80}")
            print(f"Ground Truth: {ground_truth}")
            print(f"Output: '{output}'")
            print(f"{'='*80}\n")

        # Handle empty outputs
        if not output or len(output.strip()) < 5:
            if self.debug:
                print(f"⚠️ Output too short or empty: '{output}'")
            return (False, None)

        # Convert ground truth
        try:
            target = float(ground_truth)
            if self.debug:
                print(f"✓ Target value: {target}")
        except:
            if self.debug:
                print(f"⚠️ Ground truth '{ground_truth}' is not numeric")
            return (False, None)

        output_lower = output.lower()

        # ================================================================
        # STRATEGY 1: "Final Answer: X" format (HIGHEST PRIORITY)
        # ================================================================
        if self.debug:
            print(f"\n🔍 Trying Strategy 1: 'Final Answer:' pattern...")

        final_answer_patterns = [
            r'final\s+answer\s*[:\-]\s*(?:.*?)(\d+(?:,\d{3})*(?:\.\d+)?)(?:\D*)$',
        ]

        for pattern in final_answer_patterns:
            matches = re.findall(pattern, output_lower)
            if matches:
                strategy = "final_answer_explicit"
                try:
                    number_str = matches[-1].replace(',', '')
                    predicted = float(number_str)
                    is_correct = abs(predicted - target) <= tolerance
                    self._track_strategy(strategy)

                    if self.debug:
                        print(f"✓✓✓ Strategy: {strategy}")
                        print(f"    All matches found: {matches}")
                        print(f"    Selected (last): '{matches[-1]}'")
                        print(f"    Extracted number: {predicted}")
                        print(f"    Target: {target}")
                        print(f"    Match: {'✓ CORRECT' if is_correct else '✗ WRONG'}")
                        print(f"    Difference: {abs(predicted - target)}")

                    return (is_correct, predicted)
                except Exception as e:
                    if self.debug:
                        print(f"✗ Failed to parse: {e}")
                    continue

        # ================================================================
        # STRATEGY 1b: Alternative "Final Answer" pattern
        # ================================================================
        if self.debug:
            print(f"\n🔍 Trying Strategy 1b: 'Final Answer' full context...")

        final_answer_full_patterns = [
            r'final\s+answer\s*[:\-]\s*(.*?)(?:\n|$)',
        ]

        for pattern in final_answer_full_patterns:
            matches = re.findall(pattern, output_lower)
            if matches:
                strategy = "final_answer_full_context"
                try:
                    answer_text = matches[-1].strip()
                    numbers_in_context = re.findall(r'(\d+(?:,\d{3})*(?:\.\d+)?)', answer_text)

                    if self.debug:
                        print(f"✓ Found 'Final Answer' context")
                        print(f"    Context: '{answer_text}'")
                        print(f"    Numbers found: {numbers_in_context}")

                    if numbers_in_context:
                        number_str = numbers_in_context[-1].replace(',', '')
                        predicted = float(number_str)
                        is_correct = abs(predicted - target) <= tolerance
                        self._track_strategy(strategy)

                        if self.debug:
                            print(f"✓✓✓ Strategy: {strategy}")
                            print(f"    Selected (last): '{numbers_in_context[-1]}'")
                            print(f"    Extracted number: {predicted}")
                            print(f"    Target: {target}")
                            print(f"    Match: {'✓ CORRECT' if is_correct else '✗ WRONG'}")

                        return (is_correct, predicted)
                except Exception as e:
                    if self.debug:
                        print(f"✗ Failed to parse: {e}")
                    continue

        # ================================================================
        # STRATEGY 2: LaTeX boxed format
        # ================================================================
        if self.debug:
            print(f"\n🔍 Trying Strategy 2: LaTeX \\boxed{{}} format...")

        boxed_patterns = [
            r'\\boxed\{(-?\d+(?:,\d{3})*(?:\.\d+)?)\}',
        ]

        for pattern in boxed_patterns:
            matches = re.findall(pattern, output)
            if matches:
                if self.debug:
                    print(f"✓ Found \\boxed{{}} matches: {matches}")

                strategy = "latex_boxed"
                try:
                    number_str = matches[-1].replace(',', '')
                    predicted = float(number_str)
                    is_correct = abs(predicted - target) <= tolerance
                    self._track_strategy(strategy)

                    if self.debug:
                        print(f"✓✓✓ Strategy: {strategy} - Found: {predicted}")

                    return (is_correct, predicted)
                except:
                    continue

        # ================================================================
        # STRATEGY 3: Other explicit markers
        # ================================================================
        if self.debug:
            print(f"\n🔍 Trying Strategy 3: Other explicit markers...")

        other_explicit_patterns = [
            r'(?:the\s+)?answer\s+is\s*[:\-]?\s*.*?(\d+(?:,\d{3})*(?:\.\d+)?)(?:\D|$)',
            r'therefore[,\s]+(?:the\s+)?answer\s+is\s*[:\-]?\s*.*?(\d+(?:,\d{3})*(?:\.\d+)?)(?:\D|$)',
            r'so[,\s]+(?:the\s+)?answer\s+is\s*[:\-]?\s*.*?(\d+(?:,\d{3})*(?:\.\d+)?)(?:\D|$)',
            r'####\s*(\d+(?:,\d{3})*(?:\.\d+)?)',
        ]

        for pattern in other_explicit_patterns:
            matches = re.findall(pattern, output_lower)
            if matches:
                if self.debug:
                    print(f"✓ Found matches with pattern '{pattern[:30]}...': {matches}")

                strategy = "explicit_marker"
                try:
                    number_str = matches[-1].replace(',', '')
                    predicted = float(number_str)
                    is_correct = abs(predicted - target) <= tolerance
                    self._track_strategy(strategy)

                    if self.debug:
                        print(f"✓✓✓ Strategy: {strategy} - Found: {predicted}")

                    return (is_correct, predicted)
                except:
                    continue

        # Strategy 4: Last number in final sentences
        sentences = [s.strip() for s in output.split('.') if s.strip()]
        if sentences:
            final_text = '. '.join(sentences[-2:]) if len(sentences) >= 2 else sentences[-1]

            # NEW: If text is repetitive (same pattern >3 times), use FIRST sentence only
            if final_text.count('=') > 5:  # Likely repetitive
                final_text = sentences[0] if sentences else final_text

            number_pattern = r'\b(\d+(?:,\d{3})*(?:\.\d+)?)\b'
            matches = re.findall(number_pattern, final_text)

            if self.debug:
                print(f"    Final text: '{final_text[:100]}...'")
                print(f"    Numbers found: {matches}")

            if matches:
                strategy = "final_sentence_number"
                try:
                    number_str = matches[-1].replace(',', '')
                    predicted = float(number_str)

                    if 0 <= predicted <= 1000000:
                        is_correct = abs(predicted - target) <= tolerance
                        self._track_strategy(strategy)

                        if self.debug:
                            print(f"✓✓✓ Strategy: {strategy} - Found: {predicted}")

                        return (is_correct, predicted)
                except:
                    pass

        # ================================================================
        # STRATEGY 5: Last number (FALLBACK)
        # ================================================================
        if self.debug:
            print(f"\n🔍 Trying Strategy 5: Last number fallback...")

        number_pattern = r'\b(\d+(?:,\d{3})*(?:\.\d+)?)\b'
        all_matches = re.findall(number_pattern, output)

        if self.debug:
            print(f"    All numbers in output: {all_matches}")

        if all_matches:
            strategy = "last_number_fallback"
            try:
                number_str = all_matches[-1].replace(',', '')
                predicted = float(number_str)

                last_match_pos = output.rfind(all_matches[-1])
                position_ratio = last_match_pos / len(output) if len(output) > 0 else 0

                if self.debug:
                    print(f"    Last number: '{all_matches[-1]}' at position {last_match_pos}")
                    print(f"    Position ratio: {position_ratio:.2%} (need >60%)")

                if position_ratio >= 0.6:
                    is_correct = abs(predicted - target) <= tolerance
                    self._track_strategy(strategy)

                    if self.debug:
                        print(f"⚠️ Strategy: {strategy} (fallback) - Found: {predicted}")

                    return (is_correct, predicted)
            except:
                pass

        # Failed to extract
        if self.debug:
            print(f"\n✗✗✗ ALL STRATEGIES FAILED")
            print(f"    No suitable numeric answer found in output")

        return (False, None)

    def _contains_match(self, output: str, ground_truth: Any, tolerance: float) -> Tuple[bool, str]:
      """ENHANCED BoolQ handling"""

      if not output or len(output.strip()) < 2:
          if self.debug:
              print(f"⚠️ Output too short or empty: '{output}'")
          return (False, None)

      # Strip markdown formatting before processing
      output_clean = output.strip().lower()
      output_clean = re.sub(r'\*\*', '', output_clean)  # Remove bold markdown **text**
      output_clean = re.sub(r'__', '', output_clean)    # Remove bold __text__
      output_clean = re.sub(r'\*', '', output_clean)    # Remove italic *text*

      gt_str = str(ground_truth).lower().strip()

      # ADD THIS BLOCK FOR BETTER DEBUG
      if self.debug:
          print(f"\n{'='*80}")
          print(f"[BOOLQ VALIDATOR DEBUG]")
          print(f"{'='*80}")
          print(f"Ground Truth: '{gt_str}'")
          print(f"Output (full): '{output_clean}'")  # ← Changed to show full output
          print(f"{'='*80}\n")

      # Special handling for yes/no (BoolQ)
      if gt_str in ['yes', 'no']:
          # ============================================================
          # CRITICAL FIX: Search in ENTIRE output, prioritizing the END
          # ============================================================

          # STRATEGY 1: Look for explicit answer markers (HIGHEST PRIORITY)
          explicit_patterns = [
              r'final\s+answer\s*[:\-]\s*(yes|no)',
              r'answer\s*[:\-]\s*(yes|no)',
              r'the\s+answer\s+(?:is|to\s+the\s+question\s+is)\s+(yes|no)',
              r'therefore[,\s]+(?:the\s+)?answer\s+is\s+(yes|no)',
          ]

          for pattern in explicit_patterns:
              match = re.search(pattern, output_clean)
              if match:
                  extracted = match.group(1)
                  if self.debug:
                      print(f"✓ Strategy: explicit_pattern - Found '{extracted}'")
                  return (extracted == gt_str, extracted)


          # STRATEGY 1.5: Check FIRST sentence (for direct answers like "No" or "Yes")
          sentences = output_clean.split('.')
          sentences = [s.strip() for s in sentences if s.strip()]

          if sentences:
              first_sentence = sentences[0].strip()

              # Check if first sentence has yes XOR no (not both)
              has_yes = re.search(r'\byes\b', first_sentence) is not None
              has_no = re.search(r'\bno\b', first_sentence) is not None

              if has_yes and not has_no:
                  if self.debug:
                      print(f"✓ Strategy: first_sentence_yes")
                  return ('yes' == gt_str, 'yes')

              if has_no and not has_yes:
                  if self.debug:
                      print(f"✓ Strategy: first_sentence_no")
                  return ('no' == gt_str, 'no')

          # STRATEGY 2: Look in LAST sentence only (avoid false positives)
          sentences = output_clean.split('.')
          sentences = [s.strip() for s in sentences if s.strip()]

          if sentences:
              last_sentence = sentences[-1].strip()

              # Check if last sentence has yes XOR no (not both)
              has_yes = re.search(r'\byes\b', last_sentence) is not None
              has_no = re.search(r'\bno\b', last_sentence) is not None

              if has_yes and not has_no:
                  if self.debug:
                      print(f"✓ Strategy: last_sentence_yes")
                  return ('yes' == gt_str, 'yes')

              if has_no and not has_yes:
                  if self.debug:
                      print(f"✓ Strategy: last_sentence_no")
                  return ('no' == gt_str, 'no')

          # STRATEGY 3: Count in FINAL 20% only
          split_point = int(len(output_clean) * 0.8)
          final_portion = output_clean[split_point:]

          yes_count = len(re.findall(r'\byes\b', final_portion))
          no_count = len(re.findall(r'\bno\b', final_portion))

          if yes_count > no_count:
              if self.debug:
                  print(f"✓ Strategy: final_portion_count - yes={yes_count}, no={no_count}")
              return ('yes' == gt_str, 'yes')
          elif no_count > yes_count:
              if self.debug:
                  print(f"✓ Strategy: final_portion_count - yes={yes_count}, no={no_count}")
              return ('no' == gt_str, 'no')

          # Failed to extract
          if self.debug:
              print(f"✗ FAILED - No yes/no found in output")

          return (False, None)

      # For other contains tasks, use simple substring match
      is_correct = gt_str in output_clean
      return (is_correct, gt_str if is_correct else None)

    def _multiple_choice_match(self, output: str, ground_truth: Any, tolerance: float, task_name: str = None) -> Tuple[bool, str]:
        """
        FIXED v6: Task-aware multiple choice validation with correct normalization

        Handles different indexing conventions:
        - HellaSwag: 0-based (0,1,2,3)
        - WinoGrande: 1-based (1,2)
        - ARC-Easy, CommonsenseQA, OpenBookQA: letters (a,b,c,d,e)
        """

        if not output:
            if self.debug:
                print(f"⚠️ Output empty")
            return (False, None)

        output_clean = output.strip().lower()
        gt_str = str(ground_truth).strip().lower()

        if self.debug:
            print(f"🔍 Multiple Choice Validation - Ground Truth: '{gt_str}', Task: '{task_name}'")
            print(f"🔍 Output: '{output_clean[:100]}...'")

        # ================================================================
        # STEP 1: Determine task-specific indexing convention
        # ================================================================
        TASK_CONVENTIONS = {
            'hellaswag': '0-based',      # 0,1,2,3
            'winogrande': '1-based',     # 1,2
            'arc_easy': 'letter',        # a,b,c,d
            'arc-easy': 'letter',        # Handle both naming styles
            'commonsense_qa': 'letter',  # a,b,c,d,e
            'commonsenseqa': 'letter',   # Handle both naming styles
            'openbookqa': 'letter',      # a,b,c,d
        }

        convention = TASK_CONVENTIONS.get(task_name, 'auto-detect')

        # Auto-detect convention from ground truth if task unknown
        if convention == 'auto-detect':
            if gt_str in ['0', '1', '2', '3', '4']:
                convention = '0-based'
            elif gt_str in ['a', 'b', 'c', 'd', 'e']:
                convention = 'letter'
            else:
                # Fallback: assume 1-based for numeric GT
                convention = '1-based' if gt_str.isdigit() else 'letter'

        if self.debug:
            print(f"🔍 Convention detected: {convention}")

        # ================================================================
        # STEP 2: FIXED - Define normalization based on convention AND ground truth
        # ================================================================
        def normalize_to_gt_format(extracted: str) -> str:
            """Convert extracted answer to ground truth format"""
            extracted = extracted.strip().lower()

            if convention == '0-based':
                # Ground truth is 0-based number (0,1,2,3,4)
                # Convert letters to 0-based numbers
                letter_to_0based = {'a': '0', 'b': '1', 'c': '2', 'd': '3', 'e': '4'}
                if extracted in letter_to_0based:
                    return letter_to_0based[extracted]
                return extracted

            elif convention == '1-based':
                # Ground truth is 1-based number (1,2,3,4,5)
                # Convert letters to 1-based numbers
                letter_to_1based = {'a': '1', 'b': '2', 'c': '3', 'd': '4', 'e': '5'}
                if extracted in letter_to_1based:
                    return letter_to_1based[extracted]
                return extracted

            else:  # letter convention
                # Ground truth is a letter (a,b,c,d,e)
                # If extracted is a letter, return as-is
                if extracted in ['a', 'b', 'c', 'd', 'e']:
                    return extracted

                # If extracted is a number, convert to letter
                # CRITICAL FIX: For letter convention, assume 0-based number input
                # (i.e., "0"→"a", "1"→"b", "2"→"c", etc.)
                if extracted in ['0', '1', '2', '3', '4', '5']:
                    number_to_letter = {
                        '0': 'a', '1': 'b', '2': 'c', '3': 'd', '4': 'e', '5': 'f'
                    }
                    return number_to_letter.get(extracted, extracted)

                return extracted

        # ================================================================
        # STRATEGY 1: Very short outputs (single character)
        # ================================================================
        if len(output_clean) <= 3 and output_clean in ['a', 'b', 'c', 'd', 'e', '0', '1', '2', '3', '4', '5']:
            strategy = "very_short_output"
            self._track_strategy(strategy)

            extracted = output_clean
            normalized = normalize_to_gt_format(extracted)

            if self.debug:
                print(f"✓ Strategy: {strategy} - Found: '{extracted}' → Normalized: '{normalized}'")

            return (normalized == gt_str, extracted)

        # ================================================================
        # STRATEGY 2: Explicit answer patterns
        # ================================================================
        explicit_patterns = [
            r'answer\s*[:\-]\s*([abcde012345])',
            r'answer\s+is\s+([abcde012345])',
            r'correct\s+answer\s*[:\-]?\s*([abcde012345])',
            r'choice\s*[:\-]\s*([abcde012345])',
            r'option\s*[:\-]\s*([abcde012345])',
            r'select\s+([abcde012345])',
            r'pick\s+([abcde012345])',
            r'choose\s+([abcde012345])',
        ]

        for pattern in explicit_patterns:
            match = re.search(pattern, output_clean)
            if match:
                extracted = match.group(1)
                normalized = normalize_to_gt_format(extracted)
                strategy = "explicit_answer"
                self._track_strategy(strategy)

                if self.debug:
                    print(f"✓ Strategy: {strategy} - Found: '{extracted}' → Normalized: '{normalized}'")

                return (normalized == gt_str, extracted)

        # ================================================================
        # STRATEGY 3: Check for negation patterns (IMPORTANT!)
        # ================================================================
        negation_patterns = [
            r'not\s+([abcde012345])',
            r'isn\'t\s+([abcde012345])',
            r'cannot\s+be\s+([abcde012345])',
            r'can\'t\s+be\s+([abcde012345])',
        ]

        negated_answers = set()
        for pattern in negation_patterns:
            for match in re.finditer(pattern, output_clean):
                negated_answers.add(match.group(1))

        if self.debug and negated_answers:
            print(f"🔍 Negated answers detected: {negated_answers}")

        # ================================================================
        # STRATEGY 4: First sentence with context filtering
        # ================================================================
        first_sentence_match = re.match(r'^([^.!?]+)', output_clean)
        if first_sentence_match:
            first_sentence = first_sentence_match.group(1).strip()

            # Context indicators that suggest it's NOT an answer
            false_positive_indicators = [
                'is a', 'as a', 'are a', 'was a', 'were a', 'be a',
                'like a', 'than a', 'such a', 'what a', 'have a',
                'has a', 'had a', 'with a', 'without a', 'for a',
                'to a', 'in a', 'on a', 'at a', 'of a', 'by a',
                'not a', 'just a', 'only a', 'quite a',
                ' a process', ' a method', ' a way', ' a system',
                ' a concept', ' a theory', ' a principle', ' a fact',
            ]

            # Find all letter/number matches in first sentence
            all_matches = list(re.finditer(r'\b([abcde012345])\b', first_sentence))

            for match in all_matches:
                found = match.group(1)

                # Skip if negated
                if found in negated_answers:
                    continue

                # Check context around the match
                start_pos = match.start()
                context_before = first_sentence[max(0, start_pos - 20):start_pos]

                # Skip if it's a false positive (e.g., "is a process")
                if any(phrase in context_before for phrase in false_positive_indicators):
                    continue

                # Check context after
                end_pos = match.end()
                if end_pos < len(first_sentence):
                    context_after = first_sentence[end_pos:min(len(first_sentence), end_pos + 20)]

                    # Skip if followed by alphanumeric (part of a word)
                    if context_after and context_after[0].isalnum():
                        continue

                    # Skip if followed by noun indicators
                    if any(noun in context_after for noun in [' process', ' method', ' way', ' system']):
                        continue

                # This looks like a valid answer!
                normalized = normalize_to_gt_format(found)
                strategy = "first_sentence_filtered"
                self._track_strategy(strategy)

                if self.debug:
                    print(f"✓ Strategy: {strategy} - Found: '{found}' → Normalized: '{normalized}'")
                    print(f"  Context: '{context_before}[{found}]{context_after[:10]}'")

                return (normalized == gt_str, found)

        # ================================================================
        # STRATEGY 5: Last occurrence in final 30% of output
        # ================================================================
        search_start = int(len(output_clean) * 0.7)
        search_region = output_clean[search_start:]

        all_matches = re.findall(r'\b([abcde012345])\b', search_region)
        if all_matches:
            # Take last match
            extracted = all_matches[-1]

            # Skip if negated
            if extracted not in negated_answers:
                normalized = normalize_to_gt_format(extracted)
                strategy = "last_occurrence_final_region"
                self._track_strategy(strategy)

                if self.debug:
                    print(f"✓ Strategy: {strategy} - Found: '{extracted}' → Normalized: '{normalized}'")
                    print(f"  All matches in final 30%: {all_matches}")

                return (normalized == gt_str, extracted)

        # ================================================================
        # STRATEGY 6: First occurrence (fallback)
        # ================================================================
        first_match = re.search(r'\b([abcde012345])\b', output_clean)
        if first_match:
            extracted = first_match.group(1)

            if extracted not in negated_answers:
                normalized = normalize_to_gt_format(extracted)
                strategy = "first_occurrence_fallback"
                self._track_strategy(strategy)

                if self.debug:
                    print(f"⚠️ Strategy: {strategy} (fallback) - Found: '{extracted}' → Normalized: '{normalized}'")

                return (normalized == gt_str, extracted)

        # Failed to extract
        if self.debug:
            print(f"✗ No multiple choice answer found in output")

        return (False, None)

    def _code_match(self, output: str, ground_truth: Any, tolerance: float) -> Tuple[bool, str]:
        code_blocks = re.findall(r'```(?:python)?\s*\n(.*?)\n```', output, re.DOTALL)
        extracted_code = code_blocks[0].strip() if code_blocks else output.strip()

        try:
            ast.parse(extracted_code)
            has_valid_syntax = True
        except:
            has_valid_syntax = False

        is_exact_match = extracted_code == str(ground_truth).strip()
        return (is_exact_match or has_valid_syntax, extracted_code)

# %% [markdown]
# ## Cell 1 — Imports & environment
_VALIDATOR = Validator(debug=False)
# %%
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import gc
import json
import time
import re
import random
import hashlib
from pathlib import Path
from datetime import datetime
from collections import deque, defaultdict
from typing import Any

import numpy as np
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from huggingface_hub import login

# Optional: math_verify for MATH dataset symbolic equivalence
try:
    from math_verify import parse, verify  # type: ignore
    HAS_MATH_VERIFY = True
except ImportError:
    HAS_MATH_VERIFY = False
    print("⚠️  math_verify not installed — using regex/numeric fallback only")

# HF login
HF_TOKEN = os.environ.get("HF_TOKEN", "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")
if HF_TOKEN:
    try:
        login(token=HF_TOKEN)
    except Exception as e:
        print(f"HF login warning: {e}")

print(f"✅ torch: {torch.__version__}")
print(f"✅ CUDA available: {torch.cuda.is_available()}, devices: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    mem_gb = torch.cuda.get_device_properties(i).total_memory / 1024**3
    print(f"   GPU {i}: {torch.cuda.get_device_name(i)} ({mem_gb:.1f} GB)")


# %% [markdown]
# ## Cell 2 — Master configuration
#
# `REWARDS_TO_RUN` controls which rewards train in this session. Default = all 5.
# To re-run a single reward, set it to e.g. `["R3"]`.

# %%
DEFAULT_REWARDS = ["R3"]
REWARDS_TO_RUN = os.environ.get("REWARDS_TO_RUN", ",".join(DEFAULT_REWARDS)).split(",")
REWARDS_TO_RUN = [r.strip() for r in REWARDS_TO_RUN if r.strip() in DEFAULT_REWARDS]
print(f"🎯 Rewards scheduled: {REWARDS_TO_RUN}")

CONFIG = {
    # ── What to train ─────────────────────────────────────────────────
    "base_model": "pixas/DECS_7B",   
    "seed": 42,

    # ── Where to save (Modal volume mount) ───────────────────────────
    "output_root": "/mnt/data70/paper2_runs",

    # ── Data ─────────────────────────────────────────────────────────
    "n_gsm8k_train": 7500,
    "n_math_train": 7500,

    # ── GRPO hyperparameters (matches Yue et al. / DAPO) ─────────────
    "learning_rate": 1e-6,
    "max_steps": 450,
    "warmup_steps": 0,
    "num_generations": 8,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 8,
    "max_prompt_length": 512,
    "max_completion_length": 4096,
    "temperature": 1.0,
    "top_p": 1.0,
    "beta": 0.0,                           # KL coef — 0 following DAPO/Yue
    "epsilon": 0.2,                        # GRPO clip range
    "logging_steps": 1,
    "save_steps": 50,
    "save_total_limit": 2,
    "bf16": True,
    "gradient_checkpointing": True,
    "use_vllm": True,
    "vllm_gpu_memory_utilization": 0.5,

    # ── Reward-specific (matches MD spec exactly) ────────────────────
    # R2: answer + length penalty
    "R2_lambda": 1.0,

    # R3: termination calibration
    "R3_calibration_factor": 1.2,
    "R3_warmup_steps": 200,
    "R3_partial_reward": 0.3,
    "R3_history_size": 5000,

    # R4: diversity maintenance
    "R4_diversity_threshold": 0.6,
    "R4_window_tokens": 100,
    "R4_min_tokens_for_check": 100,
    "R4_partial_reward": 0.3,

    # R5: simplified LASER-D concept (NOT the published code — see MD)
    "R5_difficulty_window": 50,
    "R5_easy_target": 300,
    "R5_medium_target": 500,
    "R5_hard_target": 800,
    "R5_length_tolerance": 0.5,
    "R5_partial_reward": 0.3,

    # ── Logging ──────────────────────────────────────────────────────
    "rollouts_per_save_log": 64,
    "report_to": "none",
}

# Set seeds
random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
torch.manual_seed(CONFIG["seed"])

# Make sure output root exists on the volume
Path(CONFIG["output_root"]).mkdir(parents=True, exist_ok=True)
print(f"✅ Output root: {CONFIG['output_root']}")

RESUME_FROM_HF = {
}



from huggingface_hub import HfApi, snapshot_download

HF_USERNAME = "Md-Hakim"  # ← SET THIS

def push_checkpoint_to_hf(checkpoint_path: str, reward_type: str, step: int):
    """Upload checkpoint to HF for cross-account resume."""
    repo_id = f"{HF_USERNAME}/paper2-{reward_type.lower()}-step{step}"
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


def download_checkpoint_from_hf(repo_id: str, local_path: str):
    """Download checkpoint from HF to resume training."""
    print(f"📥 Downloading {repo_id}...")
    path = snapshot_download(repo_id=repo_id, local_dir=local_path)
    print(f"✅ Downloaded to: {path}")
    return path


# %% [markdown]
# ## Cell 3 — Answer extraction & verification (shared by all rewards)

# %%
def extract_gsm8k_answer(solution: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", solution)
    return m.group(1).replace(",", "").strip() if m else ""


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


# %% [markdown]
# ## Cell 4 — Five reward function classes (R1–R5)

# %%
# Tokenizer for length measurements (built once, reused across runs)
_LEN_TOK = None
def get_len_tokenizer():
    global _LEN_TOK
    if _LEN_TOK is None:
        _LEN_TOK = AutoTokenizer.from_pretrained(CONFIG["base_model"])
    return _LEN_TOK


def count_tokens(text: str) -> int:
    return len(get_len_tokenizer().encode(text, add_special_tokens=False))


def vocab_diversity(token_ids):
    return len(set(token_ids)) / len(token_ids) if token_ids else 0.0


# R1: Answer-only
class RewardR1:
    name = "R1_answer_only"

    def __init__(self):
        self.last_diagnostics = {}

    def __call__(self, completions, **kwargs):
        answers = kwargs["answer"]
        rewards, diags = [], []
        for completion, gt in zip(completions, answers):
            pred = extract_predicted_answer(completion)
            correct = verify_answer(pred, gt)
            rewards.append(1.0 if correct else 0.0)
            diags.append({"correct": correct, "pred": pred[:50], "gt": gt[:50]})
        self.last_diagnostics = {"per_rollout": diags}
        return rewards

    def state(self):
        return {"name": self.name}


# R2: Answer + length penalty
class RewardR2:
    name = "R2_answer_plus_length_penalty"

    def __init__(self, lambda_, max_len):
        self.lambda_ = lambda_
        self.max_len = max_len
        self.last_diagnostics = {}

    def __call__(self, completions, **kwargs):
        answers = kwargs["answer"]
        rewards, diags = [], []
        for completion, gt in zip(completions, answers):
            pred = extract_predicted_answer(completion)
            correct = verify_answer(pred, gt)
            tokens = count_tokens(completion)
            if not correct:
                reward = 0.0
            else:
                penalty = self.lambda_ * (tokens / self.max_len)
                reward = max(0.0, 1.0 - penalty)
            rewards.append(reward)
            diags.append({"correct": correct, "tokens": tokens, "reward": reward})
        self.last_diagnostics = {"per_rollout": diags}
        return rewards

    def state(self):
        return {"name": self.name, "lambda": self.lambda_, "max_len": self.max_len}


# R3: Answer + termination calibration
class RewardR3:
    name = "R3_answer_plus_termination_calibration"

    def __init__(self, factor, warmup_steps, partial_reward, history_size):
        self.factor = factor
        self.warmup_steps = warmup_steps
        self.partial_reward = partial_reward
        self.correct_lengths = deque(maxlen=history_size)
        self.step = 0
        self.median_history = []
        self.last_diagnostics = {}

    # CHANGE 3: current_median in RewardR3
    def current_median(self):
        if not self.correct_lengths:
            return float("inf")
        med = float(np.median(list(self.correct_lengths)))
        return max(med, 100)  # ← ADD THIS LINE

    def __call__(self, completions, **kwargs):
        answers = kwargs["answer"]
        rewards, diags, new_correct_lengths = [], [], []

        for completion, gt in zip(completions, answers):
            pred = extract_predicted_answer(completion)
            correct = verify_answer(pred, gt)
            tokens = count_tokens(completion)

            if not correct:
                rewards.append(0.0)
                diags.append({"correct": False, "tokens": tokens, "reward": 0.0})
                continue

            new_correct_lengths.append(tokens)

            if self.step < self.warmup_steps:
                reward, regime = 1.0, "warmup"
            else:
                median = self.current_median()
                threshold = self.factor * median
                if tokens <= threshold:
                    reward, regime = 1.0, "efficient"
                else:
                    reward, regime = self.partial_reward, "verbose"

            rewards.append(reward)
            diags.append({
                "correct": True, "tokens": tokens, "reward": reward,
                "regime": regime, "median": self.current_median(),
            })

        self.correct_lengths.extend(new_correct_lengths)
        self.median_history.append((self.step, self.current_median()))
        self.step += 1
        self.last_diagnostics = {
            "per_rollout": diags, "step": self.step,
            "median": self.current_median(),
            "n_correct_in_history": len(self.correct_lengths),
        }
        return rewards

    def state(self):
        return {
            "name": self.name,
            "factor": self.factor,
            "warmup_steps": self.warmup_steps,
            "partial_reward": self.partial_reward,
            "step": self.step,
            "current_median": self.current_median(),
            "history_size": len(self.correct_lengths),
            "median_history": self.median_history[-200:],
            "recent_correct_lengths": list(self.correct_lengths)[-100:],
        }


# R4: Answer + diversity maintenance
class RewardR4:
    name = "R4_answer_plus_diversity_maintenance"

    def __init__(self, threshold, window_tokens, min_tokens, partial_reward):
        self.threshold = threshold
        self.window_tokens = window_tokens
        self.min_tokens = min_tokens
        self.partial_reward = partial_reward
        self.diversity_history = []
        self.step = 0
        self.last_diagnostics = {}

    def rolling_diversity_ok(self, completion):
        token_ids = get_len_tokenizer().encode(completion, add_special_tokens=False)
        if len(token_ids) < self.min_tokens:
            d = vocab_diversity(token_ids)
            return d >= self.threshold, d
        if len(token_ids) <= self.window_tokens:
            d = vocab_diversity(token_ids)
            return d >= self.threshold, d
        min_d = 1.0
        stride = max(self.window_tokens // 4, 1)
        for i in range(0, len(token_ids) - self.window_tokens + 1, stride):
            d = vocab_diversity(token_ids[i:i + self.window_tokens])
            if d < min_d:
                min_d = d
        return min_d >= self.threshold, min_d

    def __call__(self, completions, **kwargs):
        answers = kwargs["answer"]
        rewards, diags, step_divs = [], [], []

        for completion, gt in zip(completions, answers):
            pred = extract_predicted_answer(completion)
            correct = verify_answer(pred, gt)
            tokens = count_tokens(completion)

            if not correct:
                rewards.append(0.0)
                diags.append({"correct": False, "tokens": tokens, "reward": 0.0})
                continue

            ok, min_d = self.rolling_diversity_ok(completion)
            step_divs.append(min_d)
            reward = 1.0 if ok else self.partial_reward
            rewards.append(reward)
            diags.append({
                "correct": True, "tokens": tokens, "reward": reward,
                "min_window_diversity": min_d, "diversity_ok": ok,
            })

        if step_divs:
            self.diversity_history.append((self.step, float(np.mean(step_divs))))
        self.step += 1
        self.last_diagnostics = {"per_rollout": diags, "step": self.step}
        return rewards

    def state(self):
        return {
            "name": self.name,
            "threshold": self.threshold,
            "window_tokens": self.window_tokens,
            "min_tokens": self.min_tokens,
            "partial_reward": self.partial_reward,
            "step": self.step,
            "mean_diversity_history": self.diversity_history[-200:],
        }


# R5: Simplified LASER-D
class RewardR5:
    name = "R5_laser_d_simplified"

    def __init__(self, easy_t, medium_t, hard_t, tol, partial, window):
        self.targets = {"easy": easy_t, "medium": medium_t, "hard": hard_t}
        self.tolerance = tol
        self.partial_reward = partial
        self.problem_history = defaultdict(lambda: deque(maxlen=window))
        self.step = 0
        self.last_diagnostics = {}

    @staticmethod
    def problem_key(prompt):
        return hashlib.md5(prompt.encode()).hexdigest()

    def estimate_difficulty(self, prompt):
        h = self.problem_history[self.problem_key(prompt)]
        if len(h) < 8:
            return "medium"
        pr = sum(h) / len(h)
        if pr >= 0.7: return "easy"
        if pr <= 0.3: return "hard"
        return "medium"

    def __call__(self, completions, **kwargs):
        prompts = kwargs["prompts"]
        answers = kwargs["answer"]
        rewards, diags = [], []

        for prompt, completion, gt in zip(prompts, completions, answers):
            pred = extract_predicted_answer(completion)
            correct = verify_answer(pred, gt)
            tokens = count_tokens(completion)
            difficulty = self.estimate_difficulty(prompt)
            target = self.targets[difficulty]

            self.problem_history[self.problem_key(prompt)].append(correct)

            if not correct:
                reward = 0.0
            else:
                lo = target * (1 - self.tolerance)
                hi = target * (1 + self.tolerance)
                reward = 1.0 if lo <= tokens <= hi else self.partial_reward

            rewards.append(reward)
            diags.append({
                "correct": correct, "tokens": tokens,
                "difficulty": difficulty, "target": target, "reward": reward,
            })

        self.step += 1
        self.last_diagnostics = {"per_rollout": diags, "step": self.step}
        return rewards

    def state(self):
        diff_dist = defaultdict(int)
        for hist in self.problem_history.values():
            if len(hist) >= 4:
                pr = sum(hist) / len(hist)
                if pr >= 0.7: diff_dist["easy"] += 1
                elif pr <= 0.3: diff_dist["hard"] += 1
                else: diff_dist["medium"] += 1
            else:
                diff_dist["unknown"] += 1
        return {
            "name": self.name,
            "targets": self.targets,
            "tolerance": self.tolerance,
            "step": self.step,
            "n_problems_tracked": len(self.problem_history),
            "difficulty_distribution": dict(diff_dist),
        }


def build_reward(reward_type):
    if reward_type == "R1":
        return RewardR1()
    if reward_type == "R2":
        return RewardR2(CONFIG["R2_lambda"], CONFIG["max_completion_length"])
    if reward_type == "R3":
        r3 = RewardR3(
            CONFIG["R3_calibration_factor"], CONFIG["R3_warmup_steps"],
            CONFIG["R3_partial_reward"], CONFIG["R3_history_size"])
        return r3
    if reward_type == "R4":
        return RewardR4(
            CONFIG["R4_diversity_threshold"], CONFIG["R4_window_tokens"],
            CONFIG["R4_min_tokens_for_check"], CONFIG["R4_partial_reward"])
    if reward_type == "R5":
        return RewardR5(
            CONFIG["R5_easy_target"], CONFIG["R5_medium_target"], CONFIG["R5_hard_target"],
            CONFIG["R5_length_tolerance"], CONFIG["R5_partial_reward"],
            CONFIG["R5_difficulty_window"])
    raise ValueError(f"Unknown reward_type: {reward_type}")


# %% [markdown]
# ## Cell 5 — Dataset construction (loaded ONCE, shared by all 5 runs)

# %%
PROMPT_TEMPLATE = "Problem: {question}\n\nSolution (put final answer in \\boxed{{}}):"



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


print("\n" + "=" * 80)
print("BUILDING SHARED DATASET (used by all 5 reward runs)")
print("=" * 80)
EXAMPLES = load_gsm8k_train(CONFIG["n_gsm8k_train"]) + load_math_train(CONFIG["n_math_train"])
random.Random(CONFIG["seed"]).shuffle(EXAMPLES)

DATASET_INFO = {
    "n_total": len(EXAMPLES),
    "n_gsm8k": sum(1 for e in EXAMPLES if e["dataset"] == "gsm8k"),
    "n_math": sum(1 for e in EXAMPLES if e["dataset"] == "math"),
    "shuffled_seed": CONFIG["seed"],
    "first_5_uids": [e["uid"] for e in EXAMPLES[:5]],
    "first_prompt_preview": EXAMPLES[0]["prompt"][:200] if EXAMPLES else "",
}
print(f"✅ Total examples: {len(EXAMPLES)} "
      f"(gsm8k: {DATASET_INFO['n_gsm8k']}, math: {DATASET_INFO['n_math']})")

TRAIN_DATASET = Dataset.from_list(EXAMPLES)

_tok = AutoTokenizer.from_pretrained(CONFIG["base_model"])
TRAIN_DATASET = TRAIN_DATASET.map(
    lambda x: {"prompt": _tok.decode(
        _tok.encode(x["prompt"], add_special_tokens=False)[:CONFIG["max_prompt_length"]],
        skip_special_tokens=True
    )}
)
print(f"✅ Prompts truncated to {CONFIG['max_prompt_length']} tokens")
# %% [markdown]
# ## Cell 6 — JSON logger callback (writes everything to volume)

# %%
class JSONLogger(TrainerCallback):
    def __init__(self, run_dir, reward_wrapper):
        self.run_dir = run_dir
        self.reward_wrapper = reward_wrapper
        self.log_path = run_dir / "training_log.jsonl"
        self.start_time = time.time()
        self.log_path.touch(exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        record = {
            "step": state.global_step,
            "epoch": state.epoch,
            "elapsed_s": round(time.time() - self.start_time, 2),
            "timestamp": datetime.now().isoformat(),
            **logs,
        }
        if hasattr(self.reward_wrapper.inner, "current_median"):
            record["reward_median"] = self.reward_wrapper.inner.current_median()
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        with open(self.run_dir / "reward_state" / f"step_{step}.json", "w") as f:
            json.dump(self.reward_wrapper.state(), f, indent=2, default=str)
        rollout_path = self.run_dir / "rollouts" / f"step_{step}_rollouts.json"
        self.reward_wrapper.dump_buffer(rollout_path)
        if step % 50 == 0:
            ckpt_path = args.output_dir + f"/checkpoint-{step}"
            if Path(ckpt_path).exists():
                push_checkpoint_to_hf(ckpt_path, self.reward_wrapper.name, step)

            # Auto-save R3 deque to HF alongside checkpoint
            inner = self.reward_wrapper.inner
            if hasattr(inner, "correct_lengths") and inner.correct_lengths:
                deque_path = self.run_dir / "reward_state" / f"r3_deque_step{step}.json"
                with open(deque_path, "w") as f:
                    json.dump({
                        "correct_lengths": list(inner.correct_lengths),
                        "step": step,
                    }, f)
                try:
                    api = HfApi()
                    repo_id = f"{HF_USERNAME}/paper2-decs_r3-step{step}"
                    api.create_repo(repo_id=repo_id, private=False, exist_ok=True)
                    api.upload_file(
                        path_or_fileobj=str(deque_path),
                        path_in_repo="r3_deque.json",
                        repo_id=repo_id,
                        repo_type="model",
                    )
                    print(f"  📤 R3 deque uploaded to {repo_id}")
                except Exception as e:
                    print(f"  ⚠️ R3 deque upload failed: {e}")

        if self.reward_wrapper.last_diagnostics:
            with open(self.run_dir / "rollouts" / f"step_{step}_diagnostics.json", "w") as f:
                json.dump(self.reward_wrapper.last_diagnostics, f, indent=2, default=str)
        print(f"  💾 step {step}: state + {len(self.reward_wrapper.buffer)} rollouts saved")


# %% [markdown]
# ## Cell 7 — Reward wrapper (sliding rollout buffer)

# %%
class RewardWrapper:
    def __init__(self, inner, buffer_size):
        self.inner = inner
        self.buffer = deque(maxlen=buffer_size)
        self.name = getattr(inner, "name", "reward")
        self.__name__ = self.name

    def __call__(self, completions, **kwargs):
        rewards = self.inner(completions, **kwargs)
        prompts = kwargs.get("prompts", [""] * len(completions))
        answers = kwargs.get("answer", [""] * len(completions))
        uids = kwargs.get("uid", [""] * len(completions))
        datasets = kwargs.get("dataset", [""] * len(completions))

        for prompt, completion, reward, gt, uid, ds in zip(
            prompts, completions, rewards, answers, uids, datasets
        ):
            pred = extract_predicted_answer(completion)
            self.buffer.append({
                "uid": uid, "dataset": ds,
                "prompt": prompt[:500],
                "completion": completion[:2500],
                "completion_full_length": len(completion),
                "completion_tokens": count_tokens(completion),
                "predicted_answer": pred[:200],
                "ground_truth": gt[:200],
                "correct": verify_answer(pred, gt),
                "reward": float(reward),
            })
        return rewards

    @property
    def last_diagnostics(self):
        return self.inner.last_diagnostics

    def state(self):
        return self.inner.state()

    def dump_buffer(self, path):
        with open(path, "w") as f:
            json.dump(list(self.buffer), f, indent=2, default=str)


# %% [markdown]
# ## Cell 8 — `train_one_reward()` — full pipeline for ONE reward

# %%
def make_run_id(reward_type):
    model_short = CONFIG["base_model"].split("/")[-1].replace(".", "_")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg_hash = hashlib.md5(
        json.dumps(CONFIG, sort_keys=True, default=str).encode()
    ).hexdigest()[:6]
    return f"{model_short}_{reward_type}_{ts}_{cfg_hash}"


def train_one_reward(reward_type, modal_volume=None):
    """Train one reward and save everything to volume. Returns RUN_DIR path."""

    run_id = make_run_id(reward_type)
    run_dir = Path(CONFIG["output_root"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "rollouts").mkdir(exist_ok=True)
    (run_dir / "reward_state").mkdir(exist_ok=True)
    (run_dir / "model").mkdir(exist_ok=True)

    with open(run_dir / "config.json", "w") as f:
        json.dump({**CONFIG, "active_reward_type": reward_type}, f, indent=2, default=str)
    with open(run_dir / "dataset_info.json", "w") as f:
        json.dump(DATASET_INFO, f, indent=2)

    print("\n" + "█" * 80)
    print(f"█  TRAINING {reward_type}")
    print(f"█  Run dir: {run_dir}")
    print("█" * 80 + "\n")

    reward_fn = build_reward(reward_type)
    reward_wrapper = RewardWrapper(reward_fn, buffer_size=CONFIG["rollouts_per_save_log"])
    print(f"✅ Reward built: {reward_fn.name}")

    training_args = GRPOConfig(
    output_dir=str(run_dir / "model"),
    run_name=run_id,
    seed=CONFIG["seed"],
    learning_rate=CONFIG["learning_rate"],
    max_steps=CONFIG["max_steps"],
    warmup_steps=CONFIG["warmup_steps"],
    per_device_train_batch_size=CONFIG["per_device_train_batch_size"],
    gradient_accumulation_steps=CONFIG["gradient_accumulation_steps"],
    gradient_checkpointing=CONFIG["gradient_checkpointing"],
    bf16=CONFIG["bf16"],
    num_generations=CONFIG["num_generations"],
    max_completion_length=CONFIG["max_completion_length"],
    temperature=CONFIG["temperature"],
    top_p=CONFIG["top_p"],
    beta=CONFIG["beta"],
    epsilon=CONFIG["epsilon"],
    use_vllm=True,   
    save_only_model=True ,
    logging_steps=CONFIG["logging_steps"],
    save_steps=CONFIG["save_steps"],
    save_total_limit=CONFIG["save_total_limit"],
    report_to=CONFIG["report_to"],
    remove_unused_columns=False,
)

    json_logger = JSONLogger(run_dir, reward_wrapper)
    trainer = GRPOTrainer(
        model=CONFIG["base_model"],
        reward_funcs=[reward_wrapper],
        args=training_args,
        train_dataset=TRAIN_DATASET,
        callbacks=[json_logger],
    )

    n_gpu = max(1, torch.cuda.device_count())
    eff_prompts = (CONFIG["per_device_train_batch_size"]
                   * n_gpu * CONFIG["gradient_accumulation_steps"])
    print(f"   Effective batch: {CONFIG['per_device_train_batch_size']} × {n_gpu} GPU × "
          f"{CONFIG['gradient_accumulation_steps']} = {eff_prompts} prompts/step")
    print(f"   Sequences/step: {eff_prompts * CONFIG['num_generations']}")

    resume_checkpoint = None
    
    t0 = time.time()
    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    elapsed = time.time() - t0
    print(f"\n✅ {reward_type} training complete in {elapsed/3600:.2f} h")

    final_model_path = run_dir / "model" / "final"
    trainer.save_model(str(final_model_path))
    try:
        trainer.processing_class.save_pretrained(str(final_model_path))
    except Exception:
        # older TRL versions
        try:
            trainer.tokenizer.save_pretrained(str(final_model_path))
        except Exception:
            pass
    print(f"✅ Final model saved: {final_model_path}")
    push_checkpoint_to_hf(str(final_model_path), reward_wrapper.name, CONFIG["max_steps"])

    with open(run_dir / "reward_state" / "final.json", "w") as f:
        json.dump(reward_fn.state(), f, indent=2, default=str)
    reward_wrapper.dump_buffer(run_dir / "rollouts" / "final_rollouts.json")

    summary = {
        "run_id": run_id,
        "reward_type": reward_type,
        "config": CONFIG,
        "dataset_info": DATASET_INFO,
        "training_completed_at": datetime.now().isoformat(),
        "training_time_seconds": elapsed,
        "training_time_hours": elapsed / 3600,
        "final_step": trainer.state.global_step,
        "final_reward_state": reward_fn.state(),
        "metrics": dict(train_result.metrics) if hasattr(train_result, "metrics") else {},
        "model_checkpoint_path": str(final_model_path),
        "next_phase_reminder": (
            "Phase 4: Run Paper 1 evaluation pipeline on this checkpoint with "
            "token ablation 300/500/1000/2000/4000 across GSM8K/MATH-500/GPQA/ARC-Easy. "
            "Compute Q-score and assign tier."
        ),
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Persist to Modal volume so data survives if next run crashes
    if modal_volume is not None:
        try:
            modal_volume.commit()
            print(f"💾 Modal volume committed for {reward_type}")
        except Exception as e:
            print(f"⚠️  Volume commit warning: {e}")

    # Free GPU memory before next reward
    print(f"\n🧹 Cleaning up after {reward_type}...")
    del trainer, reward_wrapper, reward_fn, json_logger, training_args
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    time.sleep(5)  # let vLLM workers release
    print("✅ Cleanup done")

    return run_dir


# %% [markdown]
# ## Cell 9 — Run all scheduled rewards & write aggregate summary

# %%
def train_all_rewards():
    """Train every reward in REWARDS_TO_RUN, sequentially. All saved to volume."""

    modal_volume = None
    try:
        import modal  # noqa: F401
        modal_volume = globals().get("DATA_VOLUME", None)
    except ImportError:
        pass

    completed, failed = [], []
    aggregate_path = Path(CONFIG["output_root"]) / f"AGGREGATE_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

    for i, reward_type in enumerate(REWARDS_TO_RUN, 1):
        print(f"\n{'='*80}")
        print(f"  STARTING REWARD {i}/{len(REWARDS_TO_RUN)}: {reward_type}")
        print(f"  Already done: {[c['reward_type'] for c in completed]}")
        print(f"{'='*80}")

        try:
            run_dir = train_one_reward(reward_type, modal_volume=modal_volume)
            completed.append({
                "reward_type": reward_type,
                "run_dir": str(run_dir),
                "status": "success",
            })
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"\n❌ FAILED on {reward_type}: {e}\n{tb}")
            failed.append({
                "reward_type": reward_type,
                "error": str(e),
                "traceback": tb[-2000:],
            })
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Incremental aggregate write so progress survives crashes
        with open(aggregate_path, "w") as f:
            json.dump({
                "rewards_scheduled": REWARDS_TO_RUN,
                "completed": completed,
                "failed": failed,
                "timestamp": datetime.now().isoformat(),
            }, f, indent=2, default=str)

        if modal_volume is not None:
            try:
                modal_volume.commit()
            except Exception:
                pass

    print("\n" + "█" * 80)
    print("█  ALL REWARDS COMPLETE")
    print("█" * 80)
    print(f"\n✅ Successful: {[r['reward_type'] for r in completed]}")
    if failed:
        print(f"❌ Failed: {[r['reward_type'] for r in failed]}")
    print(f"\n📄 Aggregate summary: {aggregate_path}")

    print("\n📁 Trained models (one per reward):")
    for r in completed:
        model_path = Path(r["run_dir"]) / "model" / "final"
        print(f"   {r['reward_type']}: {model_path}")

    print(f"\n🎯 Next: Phase 4 — run Paper 1 evaluation pipeline on each checkpoint above.")
    return completed, failed


# Auto-run when imported/executed (set AUTO_RUN=0 to disable)
if os.environ.get("AUTO_RUN", "1") == "1":
    completed, failed = train_all_rewards()