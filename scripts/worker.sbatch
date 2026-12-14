#!/bin/bash
#SBATCH --job-name=c2-worker
#SBATCH --partition=alpha
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%x_%j.out
# Pull-based experiment worker. GPU count is set at submit time (--gres=gpu:N):
#   1 GPU  -> routed to the RTX PRO 6000 pool by the cluster submit filter
#   >=2    -> H100 / H200 nodes
# WPG = worker processes per GPU (default 2; a 0.5B model leaves most of an 80-96 GB GPU idle).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export JOB_END_EPOCH=$(date -d "$(scontrol show job $SLURM_JOB_ID | grep -oP 'EndTime=\K\S+')" +%s)
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
NGPU=$(nvidia-smi -L | wc -l)
WPG=${WPG:-2}
for g in $(seq 0 $((NGPU-1))); do
  for w in $(seq 1 $WPG); do
    CUDA_VISIBLE_DEVICES=$g ~/venv-gpu/bin/python src/worker.py &
    sleep 20   # stagger claims / model loads
  done
done
wait
