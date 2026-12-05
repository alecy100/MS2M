#!/bin/bash
# Execute a notebook headlessly on a GPU node; outputs are saved back into the notebook (in place).
#
# Usage (from the repo root; logs/ must exist first):
#   mkdir -p logs
#   sbatch --job-name=smoke scripts/run_notebook.sbatch notebooks/slurm_smoke_test.ipynb
#
# A specific GPU type:  sbatch --gres=gpu:a5000:1 ... (command-line flags override the #SBATCH lines below)
# Resubmitting after a crash is safe: the notebook re-runs from the top, training resumes from last.pt and
# generation resumes from its jsonl. Outputs are written into the notebook only if every cell succeeds;
# on an error the notebook is left unchanged and the traceback is in logs/<job-name>_<job-id>.out.
#SBATCH --job-name=notebook
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
NB="${1:?usage: sbatch scripts/run_notebook.sbatch <notebook.ipynb>}"
cd "$SLURM_SUBMIT_DIR"
export TOKENIZERS_PARALLELISM=false
# ~/.local has a TensorFlow 2.15 without its `absl` dependency; transformers imports any TF it finds and crashes.
# USE_TF=0 makes transformers ignore TF (the kernel inherits this environment).
export USE_TF=0

# nbconvert comes from the base conda install; the "dreams" kernel runs the project's env by absolute path.
JUPYTER="${JUPYTER:-/usr/pkg/miniconda-23.9.0/bin/jupyter}"

echo "job $SLURM_JOB_ID on $(hostname) | notebook $NB | started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"$JUPYTER" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dreams \
    --ExecutePreprocessor.timeout=-1 \
    "$NB"

echo "finished $(date)"
