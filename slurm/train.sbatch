#!/bin/bash
# Template: edit the #SBATCH lines for your cluster (partition names, GPU syntax, time limit).
#SBATCH --job-name=msgen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/%x-%j.out

# usage: sbatch slurm/train.sbatch configs/baseline.yaml [key=value ...]
set -euo pipefail
CONFIG=${1:-configs/baseline.yaml}; shift || true

export PYTHONNOUSERSITE=1
unset CONDA_CHANNELS          # the broken space-separated variable from earlier
eval "$(conda shell.bash hook)"
conda activate dreams

cd "$(dirname "$0")/.."       # project root
nvidia-smi | head -15
python -m src.train --config "$CONFIG" "$@" train.resume=true
