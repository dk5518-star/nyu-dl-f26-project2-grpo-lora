#!/bin/bash
#SBATCH --job-name=c2-controller
#SBATCH --partition=alpha
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=standard
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/slurm/controller_%j.out
# Self-resubmitting controller (every ~20 min): requeue stale runs, update leaderboard + best
# submission, generate new experiments, keep worker jobs alive, then resubmit itself.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
python3 src/controller.py
if [ ! -f exp/STOP ] && [ "$(date +%s)" -lt "$(date -d '2026-12-20 20:00' +%s)" ]; then
  sbatch --begin=now+20minutes scripts/controller.sbatch
fi
