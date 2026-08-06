


from collections import deque
import json
from src.training.utils.common import extract_predicted_answer, verify_answer, count_tokens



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
