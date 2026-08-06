# R3: Answer + termination calibration
from collections import deque
import numpy as np
from src.training.utils.common import extract_predicted_answer, verify_answer, count_tokens


class RewardR3:
    """
    R3: Answer-Correctness + Termination Calibration Reward.

    Core Idea:
        Reward correct answers fully only if the solution length stays within
        a dynamically computed threshold based on the running median of all
        previously correct solution lengths. Verbose-but-correct answers get
        a reduced partial reward, pushing the model toward concise reasoning.

    How It Works:
        1. Warmup Phase (step < warmup_steps):
           - All correct answers get reward = 1.0 regardless of length.
           - This builds up a meaningful length history before penalizing.

        2. Calibration Phase (step >= warmup_steps):
           - Compute median token length of all correct solutions seen so far.
           - Set threshold = factor * median  (default factor=1.2, so 20% slack).
           - If tokens <= threshold → reward = 1.0  (efficient)
           - If tokens >  threshold → reward = partial_reward  (verbose)

    Threshold Adapts Over Training:
        As the model gets better and produces shorter correct solutions,
        the median drops, and the threshold tightens automatically.
        No manual schedule needed — the reward self-calibrates.

    Args:
        factor (float): Multiplier on median to set the length threshold.
                        1.2 = allow up to 20% above median before penalizing.
        warmup_steps (int): Steps before length calibration kicks in.
        partial_reward (float): Reward for correct-but-verbose completions (e.g. 0.3).
        history_size (int): Max correct-length samples to keep in the rolling deque.

    Reward Table:
        | Correct | Length vs Threshold | Reward         |
        |---------|---------------------|----------------|
        | No      | —                   | 0.0            |
        | Yes     | warmup phase        | 1.0            |
        | Yes     | <= threshold        | 1.0 (efficient)|
        | Yes     | >  threshold        | partial_reward |
    
    """
    
    
    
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

