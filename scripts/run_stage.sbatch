#!/bin/bash
# Usage (from the repo root):   sbatch scripts/run_stage.sbatch models/configs/stage1_resampler8.json [N_GEN]
# Edit the #SBATCH lines and the environment activation for your cluster.
#SBATCH --job-name=spec2smiles
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
source ~/.bashrc
conda activate YOUR_ENV            # <- your environment
cd "$SLURM_SUBMIT_DIR"
export TOKENIZERS_PARALLELISM=false

# Runs are resumable: if the job is killed, resubmit the same command and it continues from last.pt.
python -m src.run --config "$1" --generate "${2:-300}"
