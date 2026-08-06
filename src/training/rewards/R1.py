from collections import deque
import numpy as np
from src.training.utils.common import extract_predicted_answer, verify_answer, count_tokens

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