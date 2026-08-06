CONFIG = {
    # ── Model ─────────────────────────────────────────────────────────
    "base_model": "pixas/DECS_7B",
    "seed": 42,

    # ── Where to save ─────────────────────────────────────────────────
    "output_root": "/mnt/data70/paper2_runs",

    # ── Data ──────────────────────────────────────────────────────────
    "n_gsm8k_train": 7500,
    "n_math_train": 7500,

    # ── GRPO hyperparameters ───────────────────────────────────────────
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
    "beta": 0.0,
    "epsilon": 0.2,
    "logging_steps": 1,
    "save_steps": 50,
    "save_total_limit": 2,
    "bf16": True,
    "gradient_checkpointing": True,
    "use_vllm": True,
    "vllm_gpu_memory_utilization": 0.5,

    # ── Reward-specific ────────────────────────────────────────────────
    "R2_lambda": 1.0,
    "HF_USERNAME" :"username",
    "R3_calibration_factor": 1.2,
    "R3_warmup_steps": 200,
    "R3_partial_reward": 0.3,
    "R3_history_size": 5000,

    

    # ── Logging ────────────────────────────────────────────────────────
    "rollouts_per_save_log": 64,
    "report_to": "none",
}