# Termination Calibration (R3)

### Termination Calibration Recovers Answers That Reasoning Models Compute but Never Express

<div align="center">

[![HF Models](https://img.shields.io/badge/🤗%20Models-R1%20%7C%20R3%20checkpoints-yellow)](https://huggingface.co/Md-Hakim)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-Rollouts-yellow)](https://huggingface.co/datasets/Md-Hakim/Termination_Calibration_R3)
[![Project page](https://img.shields.io/badge/Project-Page-177245)](https://logicsame.github.io/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

> **TL;DR** — Under deployment token budgets, reasoning models mostly fail not because they cannot solve the problem, but because they do not *stop*. Forced to answer when a 1,000-token budget runs out, a distilled 7B model's MATH-500 accuracy rises from 34.1% to 55.5%: answers computed, but never expressed. We introduce **R3**, a single trajectory-level reward that calibrates *when to stop* to the policy's own recent correct-solution lengths. No auxiliary judge, no token-level labels, no curriculum. R3 exceeds LASER-DE and DECS in all 30 budget–dataset comparisons at roughly half their tokens and about twice their speed (ICLR 2027).

---

## Overview

Reasoning models trained with RLVR (o1, DeepSeek-R1, Kimi k1.5, etc.) are evaluated under generous token budgets but deployed under hard ones. This repository is the implementation behind our diagnosis of that gap and our fix:

- **Diagnosis**: budgeted accuracy obeys an exact identity, `Acc(B) = c(B)·A_c(B) + (1 − c(B))·A_t(B)` — completion rate `c(B)`, per-completion accuracy `A_c(B)`, and the accuracy credited to truncated traces `A_t(B)`. Across an 11-model, 3-dataset, 5-budget grid (~49,500 budgeted assessments), per-completion accuracy barely moves with budget (90–94% wherever completions are plentiful; −3.0 to +3.7 points on problems both models complete) — the steep accuracy-vs-budget curves the field reports are mainly **completion curves**, not capability curves.
- **Mechanism**: **R3** is a single trajectory-level GRPO reward. It grants full credit to a correct rollout only if its length falls within a threshold `τ_t = 1.2 × max(median(recent correct-solution lengths), 100)`. The threshold self-calibrates as the policy improves — no fixed target, no external judge, no curriculum schedule.
- **Result**: on MATH-500 at a 4,000-token budget, R3 raises accuracy from 74.9% (base) to 90.3% while cutting mean generation from 2,344 to 738 tokens, and generates about half the tokens of LASER-DE and DECS (738 vs. 1,413–1,515) at about twice their speed (13.8 s vs. 27.9–29.5 s per problem), all under one uniform enforced-budget protocol. Against six released efficiency methods, R3 scores higher in 81 of 90 budget–dataset comparisons.
- **Causal isolation**: R1 (correctness-only) and R3 share identical data, steps and optimizer — the only difference is the termination term — so the R3 − R1 gap isolates the contribution of termination calibration from all other effects of RL training. A within-run control (the first 200 steps of the R3 run use correctness-only reward) timestamps the mechanism.

This repo contains the training code for the reward conditions, the evaluation harness (budgeted grid, truncation classifier, answer extractor) and the scripts used to produce the reported statistics.

🤗 **Rollout dataset**: [huggingface.co/datasets/Md-Hakim/Termination_Calibration_R3](https://huggingface.co/datasets/Md-Hakim/Termination_Calibration_R3)
🤗 **Trained checkpoints (R1, R3 × 3 backbones)**: [huggingface.co/Md-Hakim](https://huggingface.co/Md-Hakim)
🌐 **Project page**: [logicsame.github.io](https://logicsame.github.io/)

### Released checkpoints

| Backbone | R1 (correctness-only) | R3 (termination calibration) |
|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | [`Md-Hakim/Deepseek_qwen_7b_Reward1`](https://huggingface.co/Md-Hakim/Deepseek_qwen_7b_Reward1) | [`Md-Hakim/Deepseek_qwen_7b_Reward3`](https://huggingface.co/Md-Hakim/Deepseek_qwen_7b_Reward3) |
| DeepSeek-R1-Distill-Llama-8B | [`Md-Hakim/DeepSeek_llama_8b_Reward1`](https://huggingface.co/Md-Hakim/DeepSeek_llama_8b_Reward1) | [`Md-Hakim/DeepSeek_llama_8b_Reward3`](https://huggingface.co/Md-Hakim/DeepSeek_llama_8b_Reward3) |
| DeepSeek-R1-Distill-Qwen-1.5B | [`Md-Hakim/DeepSeek_qwen_1.5b_Reward1`](https://huggingface.co/Md-Hakim/DeepSeek_qwen_1.5b_Reward1) | [`Md-Hakim/DeepSeek_qwen_1.5b_Reward3`](https://huggingface.co/Md-Hakim/DeepSeek_qwen_1.5b_Reward3) |

Composition condition (R3 applied to the released DECS-7B checkpoint): [`Md-Hakim/Decs_Reward3`](https://huggingface.co/Md-Hakim/Decs_Reward3).

---

## Repository structure

```
Termination-Calibration-R3-/
├── configs/                       # experiment configs (backbone, reward, budget grid)
├── src/
│   ├── evaluation/
│   │   ├── dataset/                dataset.py          # HF dataset loading / upload
│   │   ├── prompt/                 prompt.py            # shared eval prompt templates
│   │   └── utils/
│   │       ├── ablation.py         # token-budget sweep (300/500/1k/2k/4k)
│   │       ├── math_validator.py   # symbolic + numeric MATH answer validation
│   │       ├── model_manager.py    # vLLM-backed model loading & generation
│   │       ├── prober.py           # cross-model prober (identical prompts, all models)
│   │       └── validator.py        # Validator: numeric / MC / boolean / code extraction
│   ├── training/
│   │   ├── dataset/                 GSM8K + MATH train-split construction
│   │   ├── log/                     JSONL training logs, reward-state checkpoints
│   │   ├── prompt/                  prompt.py
│   │   ├── rewards/
│   │   │   ├── build_reward.py      # reward factory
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
git clone https://github.com/logicsame/Termination-Calibration-R3-.git
cd Termination-Calibration-R3-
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

Each training arm was run on **2× H200** via TRL's `GRPOTrainer` with vLLM rollouts, bf16 and gradient checkpointing. A single 7B arm takes ≈12.6 H200-hours for 450 steps. Modal deployment is supported (see [Training on Modal](#training-on-modal)); a local multi-GPU machine works the same way without it.

Set your HuggingFace token before running anything that pushes or pulls checkpoints:

```bash
export HF_TOKEN=hf_...
```

---

## Quickstart: train R3 from scratch

```bash
python train_main.py --rewards R3 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
```

This reproduces the main R3 arm with the paper's hyperparameters (GRPO, 450 steps, group size 8, learning rate 1e-6, warm-up `T_w=200`, calibration factor `1.2×`, partial credit `0.3`, window `W=5000`, median floor 100 tokens). Always pass `--model` explicitly: the default backbone in `config.py` is not necessarily one of the paper's backbones.

### CLI reference

`train_main.py` is a thin, fully overridable wrapper around `src/training/utils/config.py::CONFIG`. Only pass what you want to change — everything else falls back to the defaults.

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
| `--rewards` | `R3` | Comma-separated list of reward conditions to run sequentially: `R1` (correctness-only control), `R3` (termination calibration). |
| `--model` | config default | Any HuggingFace model ID. Use one of the three paper backbones (below) to reproduce the paper. |
| `--output_root` | config default | Where run directories (checkpoints, logs, reward state, rollouts) are written. |
| `--max_steps` | `450` | Training steps. |
| `--learning_rate` | `1e-6` | GRPO learning rate. |

**To reproduce the three paper backbones**, run one call per backbone:

```bash
python train_main.py --rewards R1,R3 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
python train_main.py --rewards R1,R3 --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B
python train_main.py --rewards R1,R3 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

Each call trains R1 and R3 back to back on the same base model, sharing data (7,500 GSM8K + 7,500 MATH training problems, seed 42), steps and optimizer. This is the paper's causal design: the R3 − R1 difference isolates the termination term, since nothing else differs between the two runs.

### What gets written

Every run produces, under `{output_root}/{run_id}/`:

```
model/final/                 trained checkpoint + tokenizer
reward_state/                per-checkpoint reward state (τ_t history, correct-length window)
rollouts/                    sampled rollouts + per-rollout diagnostics, dumped every save_steps
config.json                  exact config used for this run
dataset_info.json            dataset composition + shuffle seed
training_log.jsonl           step-by-step training log (loss, reward, entropy, τ_t, ...)
summary.json                 final metrics + checkpoint path
```

Checkpoints are also pushed to the Hub every `save_steps` and at the end of training (see `push_checkpoint_to_hf` in `trainer.py`). Set `HF_USERNAME` in `src/training/utils/config.py` to your own namespace before running if you intend to publish your own checkpoints.

### The reward conditions

| Reward | What it does | Role in the paper |
|---|---|---|
| **R1** | Correctness only: `reward = 1` if the answer matches the ground truth, else `0`. | Matched control — isolates the termination term when compared against R3. It also shows the standard RLVR recipe's failure mode: at tight budgets it falls *below* the untrained base model. |
| **R3** | Termination calibration (ours). Full credit (`1.0`) for a correct answer within `τ_t = 1.2 × max(median(recent correct lengths), 100)`; partial credit (`0.3`) for correct but longer answers; `0` for incorrect answers, regardless of length. `τ_t` is recomputed every step from a sliding window (`W=5,000`) of the policy's own correct-rollout lengths. Inactive for the first `T_w=200` steps, where it reduces exactly to R1 — the paper's within-run control. | The method. See `src/training/rewards/R3.py` and §2.3 of the paper. |

The paper also reports a matched linear length penalty, **R2** (a correct answer earns `1 − 0.7·ℓ/4096`; Appendix R). It was trained later, with a re-implementation on a newer TRL release, so it is not one of the `--rewards` options above. Other conditions in the reward factory are internal ablations and are not part of the paper.

`LASER-DE` and `DECS` in the results tables refer to the officially released checkpoints, evaluated from their released weights, not to re-implementations.

---

## Evaluation: the budgeted grid

```bash
python -m src.evaluation_main \
  --models Md-Hakim/Deepseek_qwen_7b_Reward3 deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --datasets gsm8k math_test arc_challenge \
  --token_limits 300 500 1000 2000 4000 \
  --n_samples 300
```

This reproduces the paper's central instrument: every model answers the **same fixed problems** (300 per dataset; 299 for MATH-500), under the **same hard token budgets**, with **one shared prompt template and one shared answer extractor** (`src/evaluation/utils/validator.py`), greedy decoding — deployment's rules, not any single method's own harness. Every cell can be decomposed with the identity `Acc(B) = c(B)·A_c(B) + (1 − c(B))·A_t(B)`.

Key components of the evaluation stack:

- **`prober.py`** — `CrossModelProber`: probes every model with identical prompts, vLLM-backed generation, greedy decoding, per-sample incremental checkpointing (survives interruption).
- **`validator.py`** — the answer-extraction ladder: last balanced `\boxed{}` → multiple-choice letter → numeric fallback, with `symbolic_equal` for MATH-style symbolic equivalence (fractions, square roots, mixed numbers) and LaTeX normalization.
- **`ablation.py`** — the token-budget sweep (`TOKEN_LIMITS = [300, 500, 1000, 2000, 4000]`) that produces the accuracy / tokens / truncation / timing grid reported in the paper's Appendix C.

Results are written incrementally to CSV (crash-safe), plus a final `aggregate_results.csv` with accuracy, mean output tokens and truncation rate per model × dataset × budget cell.

---

## Reproducing specific paper results

| Paper artifact | How to reproduce |
|---|---|
| Table 1 (main results) | `evaluation_main.py` on the five Qwen-7B-backbone models (Base, R1, LASER-DE, DECS, R3) plus the four released baselines (DLER, LC-R1, Arora & Zanette, AdaptThink); datasets `{math_test, gsm8k, arc_challenge}`; Table 1 shows budgets `{300, 1000, 4000}` of the full five-budget grid. |
| Fig. 2 / decomposition (`Acc = c·A_c + (1−c)·A_t`) | computed post hoc from the raw budget-sweep CSVs — see `src/evaluation/utils/ablation.py::print_summary`. |
| Fig. 3 (training dynamics, τ_t trajectory) | parse `training_log.jsonl` + `reward_state/step_*.json` from an R3 run — `reward_median` is logged at every step. |
| Latent-answer scans (43.6% lenient, 21.0% shuffled-answer chance; 7.0% strict; 8.2% scored-correct on AIME) | run the truncation classifier and the lenient / strict scans over the base model's **truncated** MATH-500 evaluation generations from the budgeted grid (all five budgets, n=1,070); the AIME rate uses the sampled AIME 2024 evaluation. |
| Cross-backbone replication (Appendix H, Table 35) | run the training commands on all three backbones, then compare R3 vs. R1 vs. Base at the 4,000-token budget per backbone. |

---

## Training on Modal

The training script detects Modal (`USE_MODAL_DEPLOY=1`) and provisions an H200 function per arm, with persistent volumes for data and the HF cache:

```bash
USE_MODAL_DEPLOY=1 modal run train_main.py --rewards R1,R3
```

Without `USE_MODAL_DEPLOY`, the same script runs directly on any CUDA-visible machine (local multi-GPU box, Slurm allocation, etc.) — nothing Modal-specific is required for local reproduction.

---

## License

Code released under the [MIT License](LICENSE). Trained checkpoints and the rollout dataset are released under their respective Hugging Face Hub licenses (see the individual repo cards).

## Acknowledgements

Backbones: the [DeepSeek-R1-Distill](https://github.com/deepseek-ai/DeepSeek-R1) series (Qwen-7B, Llama-8B, Qwen-1.5B). Training is built on [TRL](https://github.com/huggingface/trl)'s `GRPOTrainer` with [vLLM](https://github.com/vllm-project/vllm) rollouts. Baselines were evaluated from their officially released checkpoints: LASER-DE, [DECS](https://pixas.github.io/decs-iclr26-site/), DLER, LC-R1, Arora & Zanette, and AdaptThink.
