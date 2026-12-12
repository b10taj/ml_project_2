#!/bin/bash
# =============================================================================
# Run one of our pipeline scripts inside a run:ai job on the EPFL RCP cluster (fallback to Kuma for the final run).
# The group scratch PVC (course-cs-433-scratch-g16) is mounted at /scratch and holds the repo, data and checkpoints:
#   /scratch/ml_project_2   repo (copied from Kuma, without .venv)
#   /scratch/nanochat       NANOCHAT_BASE_DIR (data/, tokenizer/, checkpoints)
#
# Submit from the jumphost (ssh <gaspar>@jumphost.rcp.epfl.ch, runai login once). Interactive = not preempted, 12 h max;
# our project guarantees 3 GPUs, so 2 (the batch must divide by 32 x GPUs):
#   runai submit nanochat-final -p course-cs-433-<gaspar> -i ghcr.io/astral-sh/uv:python3.10-bookworm -g 2 --interactive \
#     --existing-pvc claimname=course-cs-433-scratch-g16,path=/scratch --large-shm \
#     --run-as-uid $(id -u) --run-as-gid $(id -g) --supplemental-groups 90244,90279 \
#     --command -- bash /scratch/ml_project_2/runs/rcp_launch.sh runs/experiment.sh
# Logs: runai logs <job> -f, and a copy in /scratch/logs/.
# =============================================================================
set -e
set -o pipefail
S="${S:-/scratch}"
SCRIPT="${1:-runs/experiment.sh}"

# the job runs as our uid without a home directory: keep everything on the PVC
export HOME="${HOME_OVERRIDE:-$S/home}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$S/nanochat}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$S/uv-cache}"
export HF_HOME="${HF_HOME:-$S/hf-cache}"
export UV_LINK_MODE=copy          # NFS volume: no hardlinks between the uv cache and .venv
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
mkdir -p "$HOME" "$NANOCHAT_BASE_DIR" "$UV_CACHE_DIR" "$HF_HOME" "$S/logs"
# the NFS volume shows files under another owner inside the container: git would refuse the repo ("dubious ownership")
git config --global --get-all safe.directory | grep -qx '\*' || git config --global --add safe.directory '*'

cd "$S/ml_project_2"
export NPROC="${NPROC:-$(nvidia-smi -L | wc -l)}"
# A100 only (bf16; the TA ruled H100s out of scope). The global batch (512 seqs) must divide by 32 x NPROC: use 1, 2 or 4 GPUs.
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [[ "$GPU_NAME" != *A100* ]] || [ "$NPROC" -lt 1 ]; then
    echo "ERROR: got '$GPU_NAME' x $NPROC, expected A100s: resubmit (see runai list nodes)" >&2
    exit 1
fi
LOG="$S/logs/rcp-$(basename "$SCRIPT" .sh)-$(date +%Y%m%d-%H%M%S).log"

{
    echo "host=$(hostname) gpus=$NPROC base=$NANOCHAT_BASE_DIR script=$SCRIPT commit=$(git rev-parse --short HEAD 2>/dev/null)"
    nvidia-smi --query-gpu=name,memory.total --format=csv
    df -h /dev/shm | tail -1
    bash "$SCRIPT"
} 2>&1 | tee "$LOG"
