#!/bin/bash
#SBATCH --job-name=c2-submit
#SBATCH --partition=alpha
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/submit_%j.out
# Scheduled Kaggle submission of the best run (user-requested). Usage: sbatch [--begin=...] scripts/submit_best.sbatch [--dry_run]
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
date
python3 src/submit_best.py "$@"
