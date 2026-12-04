#!/bin/bash
# =============================================================================
# Run one of our pipeline scripts as a SLURM job on SCITAS Kuma.
#
#   sbatch runs/slurm_kuma.sh runs/smoke_cpu.sh                     # quick check (~few min)
#   sbatch --gpus=4 --cpus-per-task=32 --time=04:00:00 runs/slurm_kuma.sh runs/baseline.sh
#
# Logs go to slurm-<jobname>-<jobid>.out in the directory you submit from.
# =============================================================================
#SBATCH --job-name=nanochat
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gpus=1                  # cs-433 QoS: max 4 GPUs per user, 3 days per job
#SBATCH --cpus-per-task=8         # l40s: max 8 cores/GPU; RAM is auto-set to 5.9 GB/core (no --mem)
#SBATCH --time=00:30:00           # shorter jobs start sooner (backfill); override for long runs
# (no --nodes=1: Kuma rejects it with "CPU count per node can not be satisfied")
#SBATCH --output=slurm-%x-%j.out

set -e
SCRIPT="${1:-runs/smoke_cpu.sh}"

# keep data, checkpoints and caches on scratch (home is small, /work/cs-433 is a shared mailbox)
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch/$USER/uv-cache}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf-cache}"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1         # show prints in the slurm log immediately
mkdir -p "$NANOCHAT_BASE_DIR" "$UV_CACHE_DIR" "$HF_HOME"

if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]; then
    echo "ERROR: job was spread over $SLURM_JOB_NUM_NODES nodes; torchrun here needs all GPUs on one node" >&2
    exit 1
fi
export NPROC="${NPROC:-${SLURM_GPUS_ON_NODE:-1}}"
cd "${SLURM_SUBMIT_DIR:-.}"

echo "host=$(hostname) gpus=$NPROC base=$NANOCHAT_BASE_DIR script=$SCRIPT commit=$(git rev-parse --short HEAD 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash "$SCRIPT"
