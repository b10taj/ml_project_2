#!/bin/bash
# =============================================================================
# Run one of our pipeline scripts as a SLURM job on SCITAS Kuma.
#
#   sbatch runs/slurm_kuma.sh runs/smoke_cpu.sh                     # quick check (~few min)
#   sbatch --gpus=4 --time=04:00:00 runs/slurm_kuma.sh runs/baseline.sh
#
# Logs go to slurm-<jobname>-<jobid>.out in the directory you submit from.
# =============================================================================
#SBATCH --job-name=nanochat
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-cpu=5G          # l40s caps RAM at ~5.9 GB per CPU -> 40 GB per GPU
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

set -e
SCRIPT="${1:-runs/smoke_cpu.sh}"

# keep data, checkpoints and caches on scratch (home is small, /work/cs-433 is a shared mailbox)
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch/$USER/uv-cache}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf-cache}"
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$NANOCHAT_BASE_DIR" "$UV_CACHE_DIR" "$HF_HOME"

export NPROC="${NPROC:-${SLURM_GPUS_ON_NODE:-1}}"
cd "${SLURM_SUBMIT_DIR:-.}"

echo "host=$(hostname) gpus=$NPROC base=$NANOCHAT_BASE_DIR script=$SCRIPT commit=$(git rev-parse --short HEAD 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash "$SCRIPT"
