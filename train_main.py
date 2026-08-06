import os
import argparse
from src.training.utils.config import CONFIG
from contextlib import contextmanager   
from src.training.trainer import train_all_rewards

VALID_REWARDS = ["R1","R3"]

def parse_args():
    parser = argparse.ArgumentParser(description="Paper 2 — GRPO Training")
    
    parser.add_argument(
        "--rewards",
        type=str,
        default="R3",
        help="Comma-separated rewards to run. e.g. R1,R2,R3  (default: R3)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="HuggingFace model ID to train. Overrides config. (default: %(default)s)"
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="Where to save runs. Overrides config."
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Max training steps. Overrides config."
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Learning rate. Overrides config."
    )

    return parser.parse_args()


def apply_overrides(args):
    """Apply CLI args to CONFIG in-place. Only overrides what was explicitly passed."""
    if args.model is not None:
        CONFIG["base_model"] = args.model
        print(f"  base_model     → {CONFIG['base_model']}")

    if args.output_root is not None:
        CONFIG["output_root"] = args.output_root
        print(f"  output_root    → {CONFIG['output_root']}")

    if args.max_steps is not None:
        CONFIG["max_steps"] = args.max_steps
        print(f"  max_steps      → {CONFIG['max_steps']}")

    if args.learning_rate is not None:
        CONFIG["learning_rate"] = args.learning_rate
        print(f"  learning_rate  → {CONFIG['learning_rate']}")


def main():
    args = parse_args()

    # Validate rewards
    rewards_to_run = [r.strip() for r in args.rewards.split(",")]
    invalid = [r for r in rewards_to_run if r not in VALID_REWARDS]
    if invalid:
        raise ValueError(f"Unknown rewards: {invalid}. Valid: {VALID_REWARDS}")

    # Apply overrides
    print("\n⚙️  Config overrides:")
    apply_overrides(args)
    print(f"\n🎯 Rewards : {rewards_to_run}")
    print(f"🤖 Model   : {CONFIG['base_model']}")
    print(f"📁 Output  : {CONFIG['output_root']}\n")

    completed, failed = train_all_rewards(rewards_to_run)

    if failed:
        exit(1)


if __name__ == "__main__":
    main()