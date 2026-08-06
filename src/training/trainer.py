import gc
import json
import time
import hashlib
import torch
from pathlib import Path
from datetime import datetime
from trl import GRPOConfig, GRPOTrainer

from src.training.utils.common import push_checkpoint_to_hf
from src.training.rewards.build_reward import build_reward
from src.training.dataset import build_dataset
from src.training.log.log import JSONLogger
from src.training.utils.config import CONFIG
from src.training.rewards.reward_warper import RewardWrapper



def make_run_id(reward_type: str) -> str:
    model_short = CONFIG["base_model"].split("/")[-1].replace(".", "_")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg_hash = hashlib.md5(
        json.dumps(CONFIG, sort_keys=True, default=str).encode()
    ).hexdigest()[:6]
    return f"{model_short}_{reward_type}_{ts}_{cfg_hash}"


def train_one_reward(reward_type: str, train_dataset, dataset_info: dict, modal_volume=None) -> Path:
    """Train one reward and save everything. Returns run_dir path."""

    run_id = make_run_id(reward_type)
    run_dir = Path(CONFIG["output_root"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "rollouts").mkdir(exist_ok=True)
    (run_dir / "reward_state").mkdir(exist_ok=True)
    (run_dir / "model").mkdir(exist_ok=True)

    with open(run_dir / "config.json", "w") as f:
        json.dump({**CONFIG, "active_reward_type": reward_type}, f, indent=2, default=str)
    with open(run_dir / "dataset_info.json", "w") as f:
        json.dump(dataset_info, f, indent=2)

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
        save_only_model=True,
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
        train_dataset=train_dataset,
        callbacks=[json_logger],
    )

    n_gpu = max(1, torch.cuda.device_count())
    eff_prompts = (CONFIG["per_device_train_batch_size"]
                   * n_gpu * CONFIG["gradient_accumulation_steps"])
    print(f"   Effective batch: {CONFIG['per_device_train_batch_size']} × {n_gpu} GPU × "
          f"{CONFIG['gradient_accumulation_steps']} = {eff_prompts} prompts/step")
    print(f"   Sequences/step: {eff_prompts * CONFIG['num_generations']}")

    t0 = time.time()
    train_result = trainer.train(resume_from_checkpoint=None)
    elapsed = time.time() - t0
    print(f"\n✅ {reward_type} done in {elapsed/3600:.2f} h")

    # Save final model
    final_model_path = run_dir / "model" / "final"
    trainer.save_model(str(final_model_path))
    try:
        trainer.processing_class.save_pretrained(str(final_model_path))
    except Exception:
        try:
            trainer.tokenizer.save_pretrained(str(final_model_path))
        except Exception:
            pass
    print(f"✅ Final model saved: {final_model_path}")
    push_checkpoint_to_hf(str(final_model_path), reward_wrapper.name, CONFIG["max_steps"])

    # Save reward state + rollouts
    with open(run_dir / "reward_state" / "final.json", "w") as f:
        json.dump(reward_fn.state(), f, indent=2, default=str)
    reward_wrapper.dump_buffer(run_dir / "rollouts" / "final_rollouts.json")

    # Save summary
    summary = {
        "run_id": run_id,
        "reward_type": reward_type,
        "config": CONFIG,
        "dataset_info": dataset_info,
        "training_completed_at": datetime.now().isoformat(),
        "training_time_seconds": elapsed,
        "training_time_hours": elapsed / 3600,
        "final_step": trainer.state.global_step,
        "final_reward_state": reward_fn.state(),
        "metrics": dict(train_result.metrics) if hasattr(train_result, "metrics") else {},
        "model_checkpoint_path": str(final_model_path),
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    if modal_volume is not None:
        try:
            modal_volume.commit()
            print(f"💾 Modal volume committed for {reward_type}")
        except Exception as e:
            print(f"⚠️  Volume commit warning: {e}")

    # Cleanup GPU memory
    print(f"\n🧹 Cleaning up after {reward_type}...")
    del trainer, reward_wrapper, reward_fn, json_logger, training_args
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    time.sleep(5)
    print("✅ Cleanup done")

    return run_dir


def train_all_rewards(rewards_to_run: list, modal_volume=None):
    """Train every reward sequentially. Dataset built once and reused."""

    # Build dataset ONCE — shared across all reward runs
    train_dataset, dataset_info = build_dataset()

    completed, failed = [], []
    aggregate_path = (
        Path(CONFIG["output_root"])
        / f"AGGREGATE_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )

    for i, reward_type in enumerate(rewards_to_run, 1):
        print(f"\n{'='*80}")
        print(f"  STARTING REWARD {i}/{len(rewards_to_run)}: {reward_type}")
        print(f"  Already done: {[c['reward_type'] for c in completed]}")
        print(f"{'='*80}")

        try:
            run_dir = train_one_reward(
                reward_type, train_dataset, dataset_info, modal_volume=modal_volume
            )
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

        # Write incrementally so progress survives crashes
        with open(aggregate_path, "w") as f:
            json.dump({
                "rewards_scheduled": rewards_to_run,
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
        print(f"❌ Failed:     {[r['reward_type'] for r in failed]}")
    print(f"\n📄 Aggregate: {aggregate_path}")
    for r in completed:
        print(f"   {r['reward_type']}: {Path(r['run_dir']) / 'model' / 'final'}")

    return completed, failed