from pathlib import Path
from datetime import datetime
from dataclasses import asdict
import pandas as pd
from typing import List, Dict, Any
from tqdm import tqdm
from src.evaluation.utils.math_validator import MathValidator, ModelResponse, DivergencePoint,ReasoningValidator, MultipleChoiceValidator
from src.evaluation.utils.prober import ReasoningTraceExtractor
from src.evaluation.utils.prober import ModelResponse, DivergencePoint
from src.evaluation.utils.model_manager import ModelManager
from src.evaluation.prompt.prompt import PromptFormatter

# ============================================================================
# CROSS-MODEL PROBER
# ============================================================================

from aiohttp_retry import List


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