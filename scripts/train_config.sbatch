#!/bin/bash
# Train one run from its config (no generation) on a GPU node.
#
# Usage (from the repo root; logs/ must exist first):
#   mkdir -p logs
#   sbatch --job-name=lora_r16 scripts/train_config.sbatch models/configs/hparam_lora_r16.json
#
# A specific GPU type:  sbatch --gres=gpu:rtx_5000:1 ... (command-line flags override the #SBATCH lines below)
# Resubmitting is safe: a finished run (metrics.json) returns immediately; an unfinished one resumes from last.pt.
#SBATCH --job-name=train
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
CONFIG="${1:?usage: sbatch scripts/train_config.sbatch <config.json>}"
cd "$SLURM_SUBMIT_DIR"
export TOKENIZERS_PARALLELISM=false
export USE_TF=0                      # transformers must not import any TensorFlow it finds
export PYTHONUNBUFFERED=1            # stream training logs into the log file as they happen
PYTHON="${PYTHON:-$HOME/.conda/envs/dreams/bin/python}"

echo "job $SLURM_JOB_ID on $(hostname) | config $CONFIG | started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"$PYTHON" -m src.run --config "$CONFIG"

echo "finished $(date)"
