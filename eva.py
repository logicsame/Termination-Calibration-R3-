import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_COMPILE_DISABLE"] = "1"  # Disable torch.compile

import torch
# torch._dynamo.config.suppress_errors = True
# torch._dynamo.disable()
# torch._dynamo.config.ignore_logger_methods = ["warning_once", "warning", "info", "debug"]
import transformers
transformers.logging.set_verbosity_error()

import re
from typing import Any, Tuple


import gzip
import bz2
import zlib
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from scipy import stats

from dataclasses import dataclass
import re
import ast
from collections import defaultdict
from typing import Any
import re
from typing import Any, Tuple, Optional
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
            r'\\boxed\{([abcdeABCDE])\}',                          # \boxed{A}
            r'answer\s*[:\-]\s*\**([abcde])\**',                   # answer: A or answer: **A**
            r'answer\s+is\s+\**([abcde])\**',                      # answer is A
            r'correct\s+answer\s+is\s+\**([abcde])\**',            # correct answer is A  
            r'option\s+\**([abcde])\**\s+is\s+correct',            # option A is correct
            r'select\s+option\s+\**([abcde])\**',                  # select option A
            r'choose\s+option\s+\**([abcde])\**',                  # choose option A
            r'therefore[,\s]+\**([abcde])\**\s+is',                # therefore A is
            r'so\s+the\s+answer\s+is\s+\**([abcde])\**',           # so the answer is A
            r'^\s*\**([abcde])\**[\s\.\)]+',                       # A. or A) at start of line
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

        if self.debug:
            print(f"✗ No explicit answer marker found — refusing to guess from raw letters")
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
    
    def extract_boxed(self, text: str) -> Optional[str]:
        """
        Extract content from the LAST \\boxed{} — handles self-correction.
        Models often produce an early wrong boxed answer then correct themselves.
        """
        # Find ALL \boxed{ occurrences, take the last one
        matches = list(re.finditer(r'\\boxed\{', text))
        if not matches:
            return None

        # Use the LAST match
        match = matches[-1]
        start = match.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
            i += 1

        if depth == 0:
            return text[start:i - 1].strip()
        return None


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


# ============================================================================
# PROMPT FORMATTER
# ============================================================================

class PromptFormatter:
    """Create consistent prompts across all models"""

    @staticmethod
    def format(question: str, task_type: str = "math") -> str:
        """
        Format question with explicit instructions for step-by-step reasoning.

        CRITICAL: This prompt MUST be identical for ALL models to ensure
        fair comparison of reasoning approaches.
        """

        if task_type == "math":
            return f"""Problem: {question}\n\nSolution (put your FINAL answer in \\boxed{{}} at the END):"""

        elif task_type == "multiple_choice":
            return f"""Question: {question}\n\nChoose the correct option (A, B, C, or D). put your FINAL answer in \\boxed{{}} at the END):"""

        elif task_type == "commonsense":
            return f"""Problem: {question}\n\nSolution (put your FINAL answer in \\boxed{{}} at the END):"""

        else:
            return question


class ModelManager:
    """vLLM-backed model manager."""

    def __init__(self, model_name: str, device: str = "cuda", debug: bool = False):
        from vllm import LLM
        from transformers import AutoTokenizer

        self.model_name = model_name
        self.debug = debug

        print(f"🔧 Loading model via vLLM: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.llm = LLM(
            model=model_name,
            dtype="float16",
            gpu_memory_utilization=0.90,
            max_model_len=4608,
            enforce_eager=True,
            download_dir="/persistent-storage/hf_cache",
            trust_remote_code=True,
        )
        print(f"✅ Model loaded via vLLM: {model_name}")

    def detect_repetition(self, text: str, threshold: int = 3) -> bool:
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        if len(sentences) < threshold:
            return False
        if len(set(sentences[-threshold:])) == 1:
            return True
        for phrase in ['The question asked', 'The answer is', 'Therefore']:
            if text.count(phrase) > 3:
                return True
        return False

    def generate(self, prompt: str, max_new_tokens: int = 300):
        from vllm import SamplingParams
        import time

        sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_new_tokens,
        )

        start = time.time()
        outputs = self.llm.generate([prompt], sampling_params, use_tqdm=False)
        gen_time = time.time() - start

        out = outputs[0]
        generated = out.outputs[0].text
        full_text = prompt + generated
        input_tokens = len(out.prompt_token_ids)
        output_tokens = len(out.outputs[0].token_ids)

        if self.debug and self.detect_repetition(generated):
            print(f"⚠️ REPETITION DETECTED")

        return full_text, gen_time, input_tokens, output_tokens

    def cleanup(self):
        del self.llm
        torch.cuda.empty_cache()
        print(f"🗑️ Cleaned up {self.model_name}")


# ============================================================================
# CROSS-MODEL PROBER
# ============================================================================

class CrossModelProber:
    """Probe multiple models with identical prompts"""

    def __init__(self, model_names: List[str], output_dir: str = "./cross_model_results",
                 debug: bool = False):
        self.model_names = model_names
        self.output_dir = Path(output_dir)
        self.debug = debug

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "raw_responses").mkdir(exist_ok=True)
        (self.output_dir / "divergence_analysis").mkdir(exist_ok=True)

        # Initialize validators
        self.math_validator = MathValidator(debug)
        self.reasoning_validator = ReasoningValidator()
        self.mc_validator = MultipleChoiceValidator()
        self.trace_extractor = ReasoningTraceExtractor(debug)

        # 🚀 CRITICAL FIX: Pre-load ALL models once
        self.model_managers = {}
        print("🚀 Pre-loading all models...")
        for model_name in self.model_names:
            try:
                self.model_managers[model_name] = ModelManager(model_name, debug=self.debug)
                print(f"✅ Pre-loaded: {model_name}")
            except Exception as e:
                print(f"❌ Failed to load {model_name}: {e}")

        print(f"📁 Output directory: {self.output_dir}")

    def probe_sample(self, sample: Dict, task_type: str) -> List[ModelResponse]:
        """
        Probe ALL models with the same sample - FIXED VERSION
        """
        question = sample['question']
        ground_truth = sample['ground_truth']
        sample_id = sample['id']
        dataset_name = sample['dataset']

        # Create identical prompt for all models
        prompt = PromptFormatter.format(question, task_type)

        if self.debug:
            print(f"\n{'='*80}")
            print(f"🔍 PROBING SAMPLE #{sample_id}")
            print(f"📝 QUESTION: {question}")
            print(f"✅ GROUND TRUTH: {ground_truth}")
            print(f"🎯 TASK TYPE: {task_type}")
            print(f"📋 PROMPT USED:\n{prompt}")
            print(f"{'='*80}\n")

        responses = []

        # 🚀 FIX: Use pre-loaded models instead of loading/unloading each time
        for model_name, manager in self.model_managers.items():
            try:
                # Generate response using pre-loaded model
                # Task-specific token limits
                TOKEN_LIMITS = {
                    'math': 400,
                    'reasoning': 200,  # BoolQ should be SHORT
                    'commonsense': 256,
                }

                # ✅ NEW: Check if sample has custom token_limit
                max_tokens = sample.get('token_limit', None)  # ← ADD THIS LINE
                if max_tokens is None:  # ← ADD THIS LINE
                    max_tokens = TOKEN_LIMITS.get(task_type, 300)  # ← KEEP THIS

                full_text, gen_time, in_tokens, out_tokens = manager.generate(
                    prompt,
                    max_new_tokens=max_tokens
                )


                # Extract just the generated part (remove prompt)
                generation = full_text[len(prompt):].strip()
                is_truncated = out_tokens >= (max_tokens - 5)

                # Extract reasoning steps
                reasoning_steps = self.trace_extractor.extract_steps(generation, task_type)

                # Extract answer
                extracted_answer = self._extract_answer(
                    generation,
                    task_type,
                    ground_truth  # ← Add this parameter!
                )
                # Validate
                is_correct = self._validate_answer(extracted_answer, ground_truth, task_type)

                if self.debug:
                    print(f"🤖 MODEL: {model_name}")
                    print(f"📤 FULL GENERATION:\n{generation}")
                    print(f"🔍 EXTRACTED ANSWER: {extracted_answer}")
                    print(f"✅ CORRECT: {is_correct}")
                    print(f"🕒 GENERATION TIME: {gen_time:.2f}s")
                    print(f"📊 TOKENS: {in_tokens} in, {out_tokens} out")
                    print(f"🔢 REASONING STEPS ({len(reasoning_steps)} steps):")
                    for i, step in enumerate(reasoning_steps, 1):
                        print(f"   {i}. {step}")
                    print(f"{'-'*60}\n")

                # Create response object
                response = ModelResponse(
                    model_name=model_name,
                    sample_id=sample_id,
                    question=question,
                    ground_truth=ground_truth,
                    task_type=task_type,
                    dataset_name=dataset_name,
                    prompt_used=prompt,
                    full_generation=generation,
                    reasoning_trace=reasoning_steps,
                    extracted_answer=extracted_answer,
                    is_correct=is_correct,
                    generation_time=gen_time,
                    num_reasoning_steps=len(reasoning_steps),
                    timestamp=datetime.now().isoformat(),
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    is_truncated=is_truncated
                )

                responses.append(response)

            except Exception as e:
                print(f"❌ Error with {model_name} on sample {sample_id}: {e}")
                import traceback
                traceback.print_exc()
                continue

        return responses

    def _extract_answer(self, text: str, task_type: str, ground_truth: Any = None) -> Any:
        if task_type == "math":
            return self.math_validator.extract_answer(text, ground_truth)
        elif task_type == "reasoning":
            return self.reasoning_validator.extract_answer(text)
        elif task_type in ("commonsense", "multiple_choice"):  # ← FIX
            return self.mc_validator.extract_answer(text, task_name="gpqa")
        else:
            return None

    def _validate_answer(self, predicted: Any, ground_truth: Any, task_type: str) -> bool:
        if task_type == "math":
            return self.math_validator.validate(predicted, ground_truth)
        elif task_type == "reasoning":
            return self.reasoning_validator.validate(predicted, ground_truth)
        elif task_type in ("commonsense", "multiple_choice"):  # ← FIX
            return self.mc_validator.validate(predicted, ground_truth)
        else:
            return False

    def probe_dataset(self, samples: List[Dict], task_type: str) -> pd.DataFrame:
        """
        Probe all models on all samples.
        Returns DataFrame with all responses.
        """
        print(f"\n{'#'*80}")
        print(f"# CROSS-MODEL PROBING: {len(self.model_names)} models × {len(samples)} samples")
        print(f"{'#'*80}\n")

        output_file = self.output_dir / "raw_responses" / "all_responses.csv"
        buffer = []

        for i, sample in enumerate(tqdm(samples, desc="Probing samples")):
            try:
                sample_responses = self.probe_sample(sample, task_type)
                buffer.extend(sample_responses)
            except Exception as e:
                print(f"❌ Error: {e}")
                continue

            # Save after every sample — survives any kill
            if buffer:
                df = pd.DataFrame([asdict(r) for r in buffer])
                df.to_csv(output_file, mode="a",
                          header=not output_file.exists(), index=False)
                buffer = []

        # Save any remaining
        if buffer:
            df = pd.DataFrame([asdict(r) for r in buffer])
            df.to_csv(output_file, mode="a",
                      header=not output_file.exists(), index=False)

        if not output_file.exists():
            print(f"⚠️ No responses collected")
            return pd.DataFrame()

        df = pd.read_csv(output_file)
        print(f"\n💾 Responses saved to: {output_file}")

        self._print_summary(df)
        self.validate_extraction_quality(df, "current_dataset")

        return df

    def _print_summary(self, df: pd.DataFrame):
        """Print summary statistics"""
        print(f"\n{'='*80}")
        print(f"📊 CROSS-MODEL SUMMARY")
        print(f"{'='*80}\n")

        print(f"Total responses: {len(df)}")
        print(f"Models: {df['model_name'].nunique()}")
        print(f"Samples: {df['sample_id'].nunique()}")

        print(f"\n📈 Accuracy by model:")
        for model in df['model_name'].unique():
            model_df = df[df['model_name'] == model]
            accuracy = model_df['is_correct'].mean()
            avg_steps = model_df['num_reasoning_steps'].mean()
            avg_time = model_df['generation_time'].mean()

            print(f"  {model}:")
            print(f"    Accuracy: {accuracy:.1%}")
            print(f"    Avg steps: {avg_steps:.1f}")
            print(f"    Avg time: {avg_time:.2f}s")


    def validate_extraction_quality(self, df: pd.DataFrame, dataset_name: str):
          """Check if extraction is working correctly"""

          print(f"\n{'='*80}")
          print(f"EXTRACTION QUALITY CHECK: {dataset_name}")
          print(f"{'='*80}\n")

          # Count failed extractions (None values)
          failed = df[df['extracted_answer'].isna()]

          print(f"Total responses: {len(df)}")
          print(f"Failed extractions: {len(failed)} ({len(failed)/len(df)*100:.1f}%)")

          # Check for suspiciously low accuracy
          for model in df['model_name'].unique():
              model_data = df[df['model_name'] == model]
              acc = model_data['is_correct'].mean()

              if acc == 0.0:
                  print(f"\n⚠️ WARNING: {model.split('/')[-1]} has 0% accuracy on {dataset_name}!")
                  print(f"   This likely indicates extraction failure, not model failure")
                  print(f"   Sample outputs:")
                  for idx, row in model_data.head(2).iterrows():
                      print(f"\n   Sample {row['sample_id']}:")
                      print(f"   Output: {row['full_generation'][:150]}...")
                      print(f"   Extracted: {row['extracted_answer']}")
                      print(f"   Ground Truth: {row['ground_truth']}")

    def cleanup_all_models(self):
        """Clean up all loaded models at the end"""
        print("🧹 Cleaning up all models...")
        for model_name, manager in self.model_managers.items():
            try:
                manager.cleanup()
                print(f"✅ Cleaned up: {model_name}")
            except Exception as e:
                print(f"❌ Error cleaning up {model_name}: {e}")
        self.model_managers = {}


# ============================================================================
# DIVERGENCE ANALYZER
# ============================================================================

class DivergenceAnalyzer:
    """Analyze where and how models' reasoning diverges"""

    def __init__(self, output_dir: Path, debug: bool = False):
        self.output_dir = output_dir
        self.debug = debug

    def analyze_divergence(self, df: pd.DataFrame) -> List[DivergencePoint]:
        """
        Find divergence points across all samples.
        """
        print(f"\n{'='*80}")
        print(f"🌳 DIVERGENCE ANALYSIS")
        print(f"{'='*80}\n")

        divergence_points = []

        # Group by sample
        for sample_id in df['sample_id'].unique():
            sample_df = df[df['sample_id'] == sample_id]

            if len(sample_df) < 2:
                continue  # Need at least 2 models

            # Get question
            question = sample_df.iloc[0]['question']

            # Compare reasoning traces
            sample_divergences = self._find_sample_divergences(sample_df, question)
            divergence_points.extend(sample_divergences)

        print(f"Found {len(divergence_points)} divergence points")

        # Save divergence analysis
        if divergence_points:
            divergence_df = pd.DataFrame([asdict(d) for d in divergence_points])
            output_path = self.output_dir / "divergence_analysis" / "divergence_points.csv"
            divergence_df.to_csv(output_path, index=False)
            print(f"💾 Divergence points saved to: {output_path}")

        return divergence_points

    def _find_sample_divergences(self, sample_df: pd.DataFrame,
                                 question: str) -> List[DivergencePoint]:
        """Find divergence points for a single sample across models"""
        sample_id = sample_df.iloc[0]['sample_id']
        divergences = []

        # Get all reasoning traces
        traces = {}
        for _, row in sample_df.iterrows():
            traces[row['model_name']] = row['reasoning_trace']

        # Find maximum number of steps
        max_steps = max(len(trace) for trace in traces.values())

        # Check each step for divergence
        for step_num in range(max_steps):
            step_texts = {}

            for model, trace in traces.items():
                if step_num < len(trace):
                    step_texts[model] = trace[step_num]

            if len(step_texts) < 2:
                continue

            # Check if steps are different
            unique_steps = list(set(step_texts.values()))

            if len(unique_steps) >= 2:
                # Found divergence!
                # Group models by their reasoning
                path_groups = {}
                for model, step_text in step_texts.items():
                    if step_text not in path_groups:
                        path_groups[step_text] = []
                    path_groups[step_text].append(model)

                # Take top 2 paths
                sorted_paths = sorted(path_groups.items(),
                                    key=lambda x: len(x[1]),
                                    reverse=True)

                if len(sorted_paths) >= 2:
                    path_a_text, path_a_models = sorted_paths[0]
                    path_b_text, path_b_models = sorted_paths[1]

                    # Count correct answers per path
                    path_a_correct = sum(
                        1 for m in path_a_models
                        if sample_df[sample_df['model_name'] == m]['is_correct'].iloc[0]
                    )
                    path_b_correct = sum(
                        1 for m in path_b_models
                        if sample_df[sample_df['model_name'] == m]['is_correct'].iloc[0]
                    )

                    # Calculate significance
                    significance = self._calculate_divergence_significance(
                        path_a_text, path_b_text
                    )

                    divergence = DivergencePoint(
                        sample_id=sample_id,
                        question=question,
                        step_number=step_num,
                        step_description=f"Step {step_num + 1}",
                        path_a_models=path_a_models,
                        path_b_models=path_b_models,
                        path_a_reasoning=path_a_text,
                        path_b_reasoning=path_b_text,
                        path_a_correct_count=path_a_correct,
                        path_b_correct_count=path_b_correct,
                        divergence_significance=significance
                    )

                    divergences.append(divergence)

        return divergences

    def _calculate_divergence_significance(self, text_a: str, text_b: str) -> float:
        """
        Calculate how different two reasoning steps are.
        Returns value between 0 (identical) and 1 (completely different).
        """
        # Simple Jaccard similarity on words
        words_a = set(text_a.lower().split())
        words_b = set(text_b.lower().split())

        if not words_a or not words_b:
            return 1.0

        intersection = len(words_a & words_b)
        union = len(words_a | words_b)

        similarity = intersection / union if union > 0 else 0
        divergence = 1.0 - similarity

        return divergence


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



"""
TOKEN LIMIT ABLATION STUDY
Test if brief responses are better because of 300-token limit or fundamentally better
"""

from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

# Pick 3-4 models to test
TEST_MODELS = [
    # "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    # "nvidia/OpenReasoning-Nemotron-7B"
    # "AIDC-AI/Marco-o1"
    # "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"
    # "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    "Md-Hakim/paper2-decs_r3-final"
    # "Md-Hakim/Deepseek_R1_training_1.5b_450"
    # "Md-Hakim/paper2-7b-r1_answer_only-step450"
    # "nvidia/DLER-R1-7B-Research"
    # "Md-Hakim/paper2-r3_answer_plus_termination_calibration-step450"
    # "hkust-nlp/Laser-DE-L4096-7B"
    # "Md-Hakim/paper2-r3_answer_plus_termination_calibration-step400"
    # "Skywork/Skywork-o1-Open-Llama-3.1-8B"
    # "meta-llama/Llama-3.1-8B-Instruct",
    # "google/gemma-2-9b-it",
]

# Token limits to test
TOKEN_LIMITS = [300,500,1000,2000,4000]

# Test on these datasets
TEST_DATASETS = {
    'gsm8k': (load_gsm8k, 'math'),
    'math_test': (load_math_test, 'math'),
    # 'gpqa': (load_gpqa, 'multiple_choice'), 
    'arc_challenge': (load_arc_challenge, 'multiple_choice')
    # 'aime': (load_aime, 'math')
}

SAMPLES_PER_DATASET = 300

OUTPUT_DIR = Path("/mnt/data71/token_ablation_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# RUN ABLATION
# ============================================================================

def run_token_ablation(start_id: int = 0, end_id: int = None):

    """Run complete token limit ablation"""
    
    print(f"\n{'#'*80}")
    print(f"# TOKEN LIMIT ABLATION STUDY")
    print(f"# Models: {len(TEST_MODELS)}")
    print(f"# Token limits: {TOKEN_LIMITS}")
    print(f"# Datasets: {len(TEST_DATASETS)}")
    print(f"{'#'*80}\n")
    
    all_results = []
    
    # For each dataset
    for dataset_name, (loader_func, task_type) in TEST_DATASETS.items():
        
        print(f"\n{'='*80}")
        print(f"DATASET: {dataset_name.upper()}")
        print(f"{'='*80}\n")
        
        # Load samples
        load_up_to = end_id if end_id is not None else SAMPLES_PER_DATASET
        samples, _ = loader_func(num_samples=load_up_to)
        end = end_id if end_id is not None else len(samples)
        samples = samples[start_id:end]
        print(f"📌 Processing samples {start_id} to {end} ({len(samples)} total)")
        # For each token limit
        for token_limit in TOKEN_LIMITS:
            
            print(f"\n📏 Testing token limit: {token_limit}")
            
            # ✅ KEY: Add token_limit to each sample
            for sample in samples:
                sample['token_limit'] = token_limit
            
            # Create prober
            prober = CrossModelProber(
                model_names=TEST_MODELS,
                output_dir=str(OUTPUT_DIR / f"{dataset_name}_{token_limit}"),
                debug=False
            )
            
            # Probe all samples
            # Probe all samples
            # ✅ AFTER
            output_file = OUTPUT_DIR / f"{dataset_name}_{token_limit}_results.csv"  # moved up
            buffer = []

            for i, sample in enumerate(tqdm(samples, desc=f"  {dataset_name} @ {token_limit} tokens")):
                try:
                    sample_responses = prober.probe_sample(sample, task_type)
                    buffer.extend(sample_responses)
                except Exception as e:
                    print(f"❌ Error: {e}")
                    continue

                # ✅ Incremental save every 10 samples — survives any kill
                if (i + 1) % 1 == 0 and buffer:
                    df = pd.DataFrame([asdict(r) for r in buffer])
                    df.to_csv(output_file, mode="a",
                            header=not output_file.exists(), index=False)
                    buffer = []

            # Save any remaining responses after the loop
            if buffer:
                df = pd.DataFrame([asdict(r) for r in buffer])
                df.to_csv(output_file, mode="a",
                        header=not output_file.exists(), index=False)

            # Read back the full file for summary stats
            if not output_file.exists():
                print(f"⚠️ No responses collected for {dataset_name} @ {token_limit}")
                continue

            df = pd.read_csv(output_file)
            
            # Calculate summary
            for model in df['model_name'].unique():
                model_df = df[df['model_name'] == model]
                accuracy = model_df['is_correct'].mean()
                avg_tokens = model_df['output_tokens'].mean()
                hit_limit = (model_df['output_tokens'] >= (token_limit - 10)).mean()
                
                result = {
                    'dataset': dataset_name,
                    'model': model,
                    'token_limit': token_limit,
                    'accuracy': accuracy,
                    'avg_output_tokens': avg_tokens,
                    'hit_limit_pct': hit_limit * 100,
                    'n_samples': len(model_df)
                }
                all_results.append(result)
            
            print(f"  ✅ Saved: {output_file}")
            
            # Cleanup
            prober.cleanup_all_models()
    
    # Save aggregate results
    if not all_results:
        print("⚠️ No results to summarize — all slices were empty or errored.")
        return
    
    results_df = pd.DataFrame(all_results)
    aggregate_file = OUTPUT_DIR / "aggregate_results.csv"
    results_df.to_csv(aggregate_file, index=False)
    
    print(f"\n{'#'*80}")
    print(f"# ABLATION COMPLETE")
    print(f"{'#'*80}")
    print(f"\n📁 Results saved to: {OUTPUT_DIR}")
    
    # Print summary
    print_summary(results_df)


def print_summary(df):
    """Print summary table"""
    
    print(f"\n{'='*80}")
    print(f"📊 SUMMARY: Accuracy by Token Limit")
    print(f"{'='*80}\n")
    
    for dataset in df['dataset'].unique():
        print(f"\n{dataset.upper()}:")
        dataset_df = df[df['dataset'] == dataset]
        
        for model in dataset_df['model'].unique():
            model_short = model.split('/')[-1]
            print(f"\n  {model_short}:")
            
            model_df = dataset_df[dataset_df['model'] == model].sort_values('token_limit')
            
            for _, row in model_df.iterrows():
                print(f"    {row['token_limit']:4d} tokens: {row['accuracy']*100:5.1f}% "
                      f"(avg tokens: {row['avg_output_tokens']:.0f}, "
                      f"hit limit: {row['hit_limit_pct']:.0f}%)")

def main(start_id: int = 0, end_id: int = None):
    from huggingface_hub import login
    login(token=os.environ.get("HF_TOKEN", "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"))
    run_token_ablation(start_id=start_id, end_id=end_id)

if __name__ == "__main__":
    START_ID = 0
    END_ID   = 300

    main(start_id=START_ID, end_id=END_ID)