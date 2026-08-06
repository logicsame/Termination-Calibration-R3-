from transformers import AutoTokenizer, TrainerCallback
import time 
from datetime import datetime
import json
from src.training.utils.config import CONFIG
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from src.training.utils.common import push_checkpoint_to_hf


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
                    repo_id = f"{CONFIG['HF_USERNAME']}/paper2-decs_r3-step{step}"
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
