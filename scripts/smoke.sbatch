#!/bin/bash
#SBATCH --job-name=c2-smoke
#SBATCH --partition=alpha
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name --format=csv,noheader
for p in steps decomp basic bare; do
  ~/venv-gpu/bin/python src/evaluate.py --prompt $p --out runs/smoke_base_$p --splits val
done
time ~/venv-gpu/bin/python src/train_grpo.py --config exp/smoke/smoke_grpo.json
time ~/venv-gpu/bin/python src/sft.py --config exp/smoke/smoke_sft.json
