# Termination Calibration (R3)

### Termination Calibration Recovers Answers That Reasoning Models Compute but Never Express

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/XXXX.XXXXX)
[![HF Datasets](https://img.shields.io/badge/🤗%20Datasets-Evaluation%20Grid-yellow)](https://huggingface.co/datasets/YOUR_HF_ORG/termination-calibration-eval)
[![HF Models](https://img.shields.io/badge/🤗%20Models-R1%20%7C%20R3%20checkpoints-yellow)](https://huggingface.co/YOUR_HF_ORG)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

> **TL;DR** — Under deployment token budgets, reasoning models don't fail because they can't solve the problem. They fail because they don't *stop*. Nearly half of a distilled model's truncated generations already contain the correct answer — computed, but never expressed. We introduce **R3**, a single trajectory-level reward that calibrates *when to stop* to the policy's own recent correct-solution lengths. No auxiliary judge, no token-level labels, no curriculum. R3 matches or exceeds specialized efficiency methods at roughly half the tokens and twice the speed.

---

## Overview

Reasoning models trained with RLVR (o1, DeepSeek-R1, Kimi k1.5, etc.) are evaluated under generous token budgets but deployed under hard ones. This repository is the full, reproducible implementation behind our diagnosis of that gap and our fix:

- **Diagnosis**: budgeted accuracy decomposes exactly into *completion rate* × *per-completion accuracy* (Eq. 2 in the paper). Across an 11-model, 3-dataset, 5-budget grid (~49,500 budgeted assessments), we show per-completion accuracy is nearly budget-invariant — the steep accuracy-vs-budget curves the field reports are **completion curves**, not capability curves.
- **Mechanism**: **R3** is a single trajectory-level GRPO reward. It grants full credit to a correct rollout only if its length falls within a threshold `τ_t = 1.2 × median(recent correct-solution lengths)`. The threshold self-calibrates as the policy improves — no fixed target, no external judge, no curriculum schedule.
- **Result**: R3 raises MATH-500 accuracy at a 4,000-token budget from 75.0% (base) to 90.3%, while cutting mean generation from 2,358 → 738 tokens — at roughly half the tokens and 2× the speed of specialized efficiency baselines (LASER-DE, DECS), evaluated under one uniform enforced-budget protocol.
- **Causal isolation**: R1 (correctness-only) and R3 share identical data, steps, and optimizer — the only difference is the termination term — so the R3 − R1 gap isolates the causal contribution of termination calibration from all other effects of RL training.

This repo contains everything needed to reproduce every table and figure in the paper: training code for all reward conditions (R1–R5), the full evaluation harness (budgeted grid, truncation classifier, answer extractor, latent-answer scans), and the analysis notebooks used to generate the reported statistics.

📄 **Paper**: [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)
🤗 **Evaluation dataset / budgeted grid results**: [huggingface.co/datasets/YOUR_HF_ORG/termination-calibration-eval](https://huggingface.co/datasets/YOUR_HF_ORG/termination-calibration-eval)
🤗 **Trained checkpoints (R1, R3 × 3 backbones)**: [huggingface.co/YOUR_HF_ORG](https://huggingface.co/YOUR_HF_ORG)

---

## Repository structure

```
TERMINATION-CALIBRATION-R3/
├── configs/                       # experiment configs (backbone, reward, budget grid)
├── src/
│   ├── evaluation/
│   │   ├── dataset/                dataset.py          # HF dataset loading / upload
│   │   ├── prompt/                 prompt.py            # shared eval prompt templates
│   │   └── utils/
│   │       ├── ablation.py         # token-budget ablation sweep (300/500/1k/2k/4k)
│   │       ├── math_validator.py   # symbolic + numeric MATH answer validation
│   │       ├── model_manager.py    # vLLM-backed model loading & generation
│   │       ├── prober.py           # cross-model prober (identical prompts, all models)
│   │       └── validator.py        # Validator: numeric / MC / boolean / code extraction
│   ├── training/
│   │   ├── dataset/                 GSM8K + MATH train-split construction
│   │   ├── log/                     JSONL training logs, reward-state checkpoints
│   │   ├── prompt/                  prompt.py
│   │   ├── rewards/
│   │   │   ├── build_reward.py      # reward factory (R1–R5)
│   │   │   ├── R1.py                # correctness-only
│   │   │   ├── R3.py                # termination calibration (ours)
│   │   │   └── reward_wrapper.py    # rollout buffer + logging wrapper
│   │   ├── utils/
│   │   │   ├── common.py
│   │   │   ├── config.py            # CONFIG dict — single source of truth for hparams
│   │   │   └── validator.py
│   │   └── trainer.py               # train_one_reward() / train_all_rewards()
│   ├── eval.py
│   └── evaluation_main.py           # entry point: full budgeted grid evaluation
├── train_main.py                    # entry point: GRPO training (this is what you run)
├── requirements.txt
├── setup.py
└── README.md
```

---

## Installation

```bash
git clone https://github.com/YOUR_GH_ORG/termination-calibration-r3.git
cd termination-calibration-r3
pip install -r requirements.txt
```

Pinned versions matter — we trained and evaluated with:

```
torch==2.5.1
transformers==4.51.3
trl==0.16.1
vllm>=0.6.6
math-verify>=0.5.2
```

Training was run on **2× H200** (per arm) via `TRL`'s `GRPOTrainer` with vLLM rollouts, bf16, and gradient checkpointing. A single 7B arm takes ≈12.6 H200-hours for 450 steps. Modal deployment is supported out of the box (see [Training on Modal](#training-on-modal) below); a local multi-GPU box works identically without it.

Set your HuggingFace token before running anything that pushes/pulls checkpoints:

```bash
export HF_TOKEN=hf_...
```

---

## Quickstart: train R3 from scratch

```bash
python train_main.py --rewards R3
```

That's it — this reproduces the R3 arm on the default backbone (`Qwen2.5-7B` in config; set `--model` to reproduce a specific paper backbone, see below) using the paper's exact hyperparameters (GRPO, 450 steps, group size 8, learning rate 1e-6, warm-up `T_w=200`, calibration factor `1.2×`, partial credit `0.3`, window `W=5000`).

### CLI reference

`train_main.py` is a thin, fully-overridable wrapper around `src/training/utils/config.py::CONFIG`. Only pass what you want to change — everything else falls back to the paper's defaults.

```bash
python train_main.py \
  --rewards R1,R3 \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --output_root ./runs \
  --max_steps 450 \
  --learning_rate 1e-6
```

| Flag | Default | Description |
|---|---|---|
| `--rewards` | `R3` | Comma-separated list of reward conditions to run sequentially. Valid: `R1` (correctness-only control), `R3` (termination calibration). |
| `--model` | config default | Any HuggingFace model ID. Use one of the three paper backbones to reproduce our results exactly (below). |
| `--output_root` | config default | Where run directories (checkpoints, logs, reward-state, rollouts) are written. |
| `--max_steps` | `450` | Training steps. |
| `--learning_rate` | `1e-6` | GRPO learning rate. |

**To reproduce the three paper backbones**, run one call per backbone:

```bash
python train_main.py --rewards R1,R3 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
python train_main.py --rewards R1,R3 --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B
python train_main.py --rewards R1,R3 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

Each call trains R1 and R3 back-to-back on the same base model, sharing data (7,500 GSM8K + 7,500 MATH train-split problems, seed 42), steps, and optimizer — this is the paper's **causal isolation design**: the R3 − R1 difference attributes the entire gap to the termination term, since nothing else differs between the two runs.

### What gets written

Every run produces, under `{output_root}/{run_id}/`:

```
model/final/                 trained checkpoint + tokenizer
reward_state/                per-checkpoint reward state (τ_t history, correct-length window)
rollouts/                    sampled rollouts + per-rollout diagnostics, dumped every save_steps
config.json                  exact config used for this run (for exact reproduction)
dataset_info.json            dataset composition + shuffle seed
training_log.jsonl           step-by-step training log (loss, reward, entropy, τ_t, ...)
summary.json                 final metrics + checkpoint path + next-phase pointer
```

Checkpoints are also pushed to the Hub every `save_steps` and at the end of training (see `push_checkpoint_to_hf` in `trainer.py`) — set `HF_USERNAME` in `src/training/utils/config.py` to your own namespace before running if you intend to publish your own checkpoints.

### The reward conditions

| Reward | What it does | Role in the paper |
|---|---|---|
| **R1** | Correctness only. `reward = 1` if answer matches ground truth, else `0`. | Matched control — isolates the termination term when compared against R3. Also demonstrates the standard RLVR recipe's failure mode: it *worsens* tight-budget accuracy relative to the untrained base. |
| **R3** | Termination calibration (ours). Full credit (`1.0`) for a correct answer within `τ_t = 1.2 × median(recent correct lengths)`; partial credit (`0.3`) for correct-but-verbose; `0` for incorrect, regardless of length. `τ_t` recomputes every step from a sliding window (`W=5,000`) of the policy's own correct-rollout lengths. Inactive for the first `T_w=200` steps (reduces exactly to R1) — this is the paper's within-run control. | The method. See `src/training/rewards/R3.py` and §4 of the paper. |

`R2`, `R4`, `R5` (length-penalty, diversity-maintenance, and a from-scratch LASER-D-style reimplementation) are present in the reward factory for internal ablation but are **not** part of the paper's headline claims — `LASER_DE` in the results tables refers to the officially released checkpoint (`hkust-nlp/Laser`), evaluated from its released weights, not a reimplementation. See the paper's Appendix I for why this distinction matters for a fair comparison.

---

## Evaluation: the budgeted grid

```bash
python -m src.evaluation_main \
  --models Md-Hakim/paper2-r3-final deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --datasets gsm8k math_test arc_challenge \
  --token_limits 300 500 1000 2000 4000 \
  --n_samples 300
```

This reproduces the paper's central instrument: every model answers the **same fixed problems**, under the **same hard token budgets**, with **one shared prompt template and one shared answer extractor** (`src/evaluation/utils/validator.py`) — deployment's rules, not any individual method's own harness. Every cell decomposes into the completion/capability identity (`Acc(B) = c(B)·A_c(B) + (1-c(B))·A_t(B)`) used throughout the paper's diagnosis.

Key components of the evaluation stack:

- **`prober.py`** — `CrossModelProber`: probes every model with identical prompts, vLLM-backed generation, greedy decoding, per-sample incremental checkpointing (survives interruption).
- **`validator.py`** — the answer-extraction ladder: last balanced `\boxed{}` → multiple-choice letter → numeric fallback, with `symbolic_equal` for MATH-style symbolic equivalence (fractions, sqrt, mixed numbers) and full LaTeX normalization.
- **`ablation.py`** — the token-budget sweep (`TOKEN_LIMITS = [300, 500, 1000, 2000, 4000]`) that produces the full accuracy/tokens/truncation/timing grid reported in the paper's Appendix C–E tables.

Results write incrementally to CSV (crash-safe) and a final `aggregate_results.csv` with accuracy, mean output tokens, and truncation rate per model × dataset × budget cell.

---

## Reproducing specific paper results

| Paper artifact | How to reproduce |
|---|---|
| Table 1 (main results) | `evaluation_main.py` on the 5 Qwen-7B-backbone models, budgets `{300, 1000, 4000}`, datasets `{math_test, gsm8k, arc_challenge}` |
| Fig. 2 / decomposition (`Acc = c·A_c + (1-c)·A_t`) | computed post-hoc from the raw ablation CSVs — see `src/evaluation/utils/ablation.py::print_summary` and the decomposition cells in the analysis notebook |
| Fig. 3 (training dynamics, τ_t trajectory) | parse `training_log.jsonl` + `reward_state/step_*.json` from an R3 run — `reward_median` is logged at every step |
| Latent-answer scans (43.8% lenient / 8.5% strict) | run the truncation classifier + lenient/strict scan over truncated generations from the base model's saved rollouts (`rollouts/*_rollouts.json`) |
| Cross-backbone replication (Table `h-replication`) | run the Quickstart command on all three backbones, then diff R3 vs R1 vs Base at the generous budget per backbone |

---

## Training on Modal

The training script auto-detects Modal (`USE_MODAL_DEPLOY=1`) and provisions an H200×1 (per-arm) function with persistent volumes for data and the HF cache:

```bash
USE_MODAL_DEPLOY=1 modal run train_main.py --rewards R1,R3
```

Without `USE_MODAL_DEPLOY`, the same script runs directly on any CUDA-visible machine (local multi-GPU box, Slurm allocation, etc.) — nothing Modal-specific is required for local reproduction.

---

## Citation

If you use this code, the checkpoints, or the evaluation dataset, please cite:

```bibtex
@article{yourname2026termination,
  title   = {Termination Calibration Recovers Answers That Reasoning Models Compute but Never Express},
  author  = {Your Name and Coauthors},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

---

## License

Code released under the [MIT License](LICENSE). Trained checkpoints and evaluation datasets are released under their respective HuggingFace Hub licenses (see individual repo cards).

## Acknowledgements

Backbones: [DeepSeek-R1-Distill](https://github.com/deepseek-ai/DeepSeek-R1) series (Qwen-7B, Llama-8B, Qwen-1.5B). Training built on [TRL](https://github.com/huggingface/trl)'s `GRPOTrainer` with [vLLM](https://github.com/vllm-project/vllm) rollouts. Baselines evaluated from officially released checkpoints: [LASER-DE](https://github.com/hkust-nlp/Laser), [DECS](https://pixas.github.io/decs-iclr26-site/).