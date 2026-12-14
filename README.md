# Arithmetic reasoning with GRPO and LoRA (Qwen2.5-0.5B-Instruct)

Code for NYU ECE-GY 7143 (Fall 2026), Deep Learning Project 2.

We train a LoRA adapter (at most 1M trainable parameters) on the frozen
**Qwen2.5-0.5B-Instruct** with **GRPO**, so that the model solves integer arithmetic
questions such as `39 * 64 - 29`. The base model weights are never changed.

| Model | Trainable params | Val acc | Easy | Medium | Hard | Kaggle public |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base model | 0 | 70.33 | 88 | 39 | 84 | - |
| Supplied GRPO baseline (our re-run) | 540,672 | 91.67 | 99 | 96 | 80 | - |
| SFT only (rejection sampling) | 540,672 | 94.67 | 99 | 100 | 85 | - |
| **Final A** (`all1qv7`) | **955,392** | **99.67** | 100 | 100 | 99 | **0.98888** |
| **Final B** (`attn4mlp1`) | **955,392** | **99.33** | 100 | 100 | 98 | **0.98888** |

Validation accuracy is in percent, on the 300 validation questions (100 per difficulty).

## What is in this repository

```
adapters/final_a/            final LoRA adapter A (best checkpoint, PEFT format)
adapters/final_b/            final LoRA adapter B
submissions/                 the submitted Kaggle CSV files of both final models
notebooks/results.ipynb      executed notebook: parameter counts, live validation accuracy,
                             test-prediction check, training plots, ablations, examples
src/evaluate.py              the exact inference script used for all submissions
src/common.py                prompt templates, answer parser, reward function, LoRA helpers
src/train_grpo.py            GRPO training (TRL GRPOTrainer + PEFT LoRA)
src/sft.py                   optional SFT warm start (rejection sampling from the model itself)
src/report_plots.py          makes the training-curve figure in the report
src/make_wave*.py            the hand-designed experiment waves (write configs to exp/queue/)
src/worker.py, controller.py job system that ran ~3,300 experiments on a SLURM cluster
src/pick_best.py, submit_best.py   ranking of runs and Kaggle submission helper
configs/final/               training configs of the two final models
configs/experiments/         configs of all named experiments in the report
results/runs/<name>/         result.json, validation curve and training log of each named run
results/all_runs.csv         one row per finished run of the full search
scripts/*.sbatch             SLURM scripts (set your own account)
data/                        competition CSV files
```

## Setup

We used Python 3.12 and one NVIDIA GPU (H100, H200 or RTX PRO 6000).

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The base model `Qwen/Qwen2.5-0.5B-Instruct` is downloaded from the Hugging Face Hub on first use.
All commands below are run from the repository root.

## Inference (exact script used for the submissions)

```bash
python src/evaluate.py --adapter adapters/final_a --prompt basic --out runs/final_a_eval
python src/evaluate.py --adapter adapters/final_b --prompt basic --out runs/final_b_eval
```

This prints validation accuracy (overall and per difficulty) and writes
`runs/final_*_eval/submission.csv` for the test set. The rules are followed exactly:

* one greedy completion per question (`do_sample=False`, `repetition_penalty=1.0`),
* at most 128 new tokens,
* one fixed prompt (`basic` in `src/common.py`), not conditioned on the row id or difficulty,
* one fixed parser (`parse_answer`: the integer after the last `FINAL:`).

Qwen's default generation config sets a repetition penalty of 1.1. We override it to 1.0 so that
decoding is plain greedy.

The frozen base model can be evaluated by leaving out `--adapter`.

## Training the final models

```bash
python src/train_grpo.py --config configs/final/final_a.json    # ~55 min on one RTX PRO 6000
python src/train_grpo.py --config configs/final/final_b.json    # ~66 min on one H100
```

Each run writes to `runs/<name>/`: `best_adapter/` (best validation checkpoint),
`final_adapter/`, `train_log.jsonl` (reward, length, loss per step), `val_curve.jsonl`
(validation accuracy every 25 steps), and `eval/` with generations and `submission.csv`.
The script prints the number of trainable parameters at the start and refuses to train above 1M.

The final recipe (both models):

* LoRA: Final A puts rank 1 on all seven linear layers and rank 7 on q and v.
  Final B puts rank 4 on q, k, v, o and rank 1 on the three MLP matrices. Both have 955,392 parameters. `alpha = 2r`.
* GRPO: 16 questions per step, 12 completions each, temperature 1.0, up to 128 completion tokens,
  no KL penalty, learning rate 2e-4 with cosine decay and 3% warm-up, 6 epochs (675 steps).
  Final A uses the DAPO token-level loss, Final B the Dr. GRPO loss.
* Reward: 1.0 for a correct answer, 0.1 for a wrong answer with a valid last line `FINAL: <int>`, else 0.
* Seed: 0 (set for Python, NumPy, PyTorch and the trainer).

### What to expect when you re-train

GRPO sampling on GPUs is not bit-exact. Two runs with the same config and the same seed
start to differ after a few steps, and they can end in different places.
The same recipe ends either near 99% (the model learns to split products into tens and ones)
or near 95-96% (it does not). See the report for details.

We checked this after the competition. We cloned this repository, installed `requirements.txt`
in a new environment, and ran the Final A command above five times (seed 0, RTX PRO 6000):

| Run | Val acc | Easy | Medium | Hard | Note |
|---|---|---|---|---|---|
| Submitted Final A | 99.67% | 100% | 100% | 99% | the adapter in `adapters/final_a` |
| Re-run 1 | 96.33% | 100% | 100% | 89% | |
| Re-run 2 | 96.33% | 100% | 100% | 89% | |
| Re-run 3 | **99.00%** | 100% | 100% | 97% | found the splitting strategy |
| Re-run 4 | 95.33% | 100% | 99% | 87% | |
| Re-run 5 | 95.33% | 100% | 100% | 86% | collapsed at step 100; best checkpoint is from step 50 |

The logs of these runs are in `results/reruns/` (numbered as in the table; each run was named `final_a`, `final_a_rerun2`, ... when it ran).
So one of five re-runs reached 99%. The others ended near 95-96%.
If you re-train, expect a result in this range, and run a few times if you want the high outcome.
The adapters in `adapters/` are the exact ones we submitted, and they reproduce the
submitted predictions exactly (600/600, see the notebook).

## Reproducing the other experiments

Every named run in the report has its config in `configs/experiments/`:

```bash
python src/train_grpo.py --config configs/experiments/baseline_repl.json   # supplied baseline
python src/train_grpo.py --config configs/experiments/w1_ref.json          # our reference run
python src/sft.py        --config configs/experiments/sft_basic_k32.json   # SFT warm start only
```

Some runs continue from an earlier adapter (`init_adapter` in the config, for example
`runs/sft_fewshot_k32/best_adapter`). Run the parent first. The naming is:

* `base_*`: frozen model with different prompts
* `baseline_repl`: the supplied GRPO baseline settings (G=4, 64 tokens, KL 0.04, lr 1e-5)
* `w1_*`: one change at a time from `w1_ref` (learning rate, group size, temperature, KL,
  reward, loss, curriculum, LoRA layout, prompt, seed)
* `sft_*`, `w2_*`, `w3_*`: SFT warm starts and SFT followed by GRPO
* `w4_*`, `w5_*`: near-1M LoRA layouts, and the final recipe on each layout
* `auto*`: configs made automatically by `src/controller.py` from the best runs so far

To run a whole wave through the job system on SLURM:

```bash
python src/make_wave1.py                 # writes configs to exp/queue/
sbatch --gres=gpu:1 scripts/worker.sbatch
sbatch scripts/controller.sbatch         # optional: keeps workers alive and generates new configs
```

## Notebook

`notebooks/results.ipynb` was executed on one GPU. It:

1. loads both adapters and prints their trainable parameter counts,
2. runs the inference code on the validation set and prints overall and per-difficulty accuracy
   for the frozen model, Final A and Final B,
3. regenerates the test predictions and compares them with the submitted CSV files,
4. plots training reward, validation accuracy and completion length,
5. shows the controlled variations, the search statistics, and some successes and failures.

## Use of AI tools

We used Claude Code (Anthropic) as a coding assistant to write the scripts in this repository and
to run the experiment pipeline. All test predictions come from the adapted Qwen model's own greedy output.

## References

* E. J. Hu et al. LoRA: Low-rank adaptation of large language models. ICLR 2022.
* Z. Shao et al. DeepSeekMath (GRPO). arXiv:2402.03300, 2024.
* Q. Yu et al. DAPO. arXiv:2503.14476, 2025.
* Z. Liu et al. Understanding R1-Zero-like training (Dr. GRPO). arXiv:2503.20783, 2025.
* Hugging Face TRL and PEFT libraries.
