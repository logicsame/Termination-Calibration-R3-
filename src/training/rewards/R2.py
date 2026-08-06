from collections import deque
import numpy as np
from src.training.utils.common import extract_predicted_answer, verify_answer, count_tokens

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
