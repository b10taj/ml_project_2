#!/bin/bash
# =============================================================================
# Submit the pretraining-mix ablations to SLURM (Kuma). Run from the repo root, on the login node.
#
#   bash runs/abl/submit.sh                           # every configs/mixtures/abl_*.json, one 4-GPU job each
#   bash runs/abl/submit.sh abl_balanced abl_no_web   # only these mixtures
#   bash runs/abl/submit.sh --control                 # fineweb-only control: re-SFT of the existing d12_baseline
#   bash runs/abl/submit.sh --dry-run ...             # print the sbatch commands only
#
# cs-433 allows 4 GPUs per user at once, so the jobs run one after the other (the others wait in the queue).
# Each pretraining is ~40 min on 4 L40S, plus ~5 min per SFT + evaluation.
# =============================================================================
set -e
DRY=""
CONTROL=""
MIXES=()
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        --control) CONTROL=1 ;;
        *) MIXES+=("$(basename "${a%.json}")") ;;
    esac
done
if [ -z "$CONTROL" ] && [ ${#MIXES[@]} -eq 0 ]; then
    for f in configs/mixtures/abl_*.json; do MIXES+=("$(basename "$f" .json)"); done
fi

submit() {  # submit <mix> <time> [VAR=value ...]
    local mix="$1" time="$2"; shift 2
    local cmd=(env MIX="$mix" "$@" sbatch --job-name="abl_${mix#abl_}" --gpus=4 --cpus-per-task=32 --time="$time"
               runs/slurm_kuma.sh runs/abl/abl_mix.sh)
    if [ -n "$DRY" ]; then echo "${cmd[@]}"; else "${cmd[@]}"; fi
}

if [ -n "$CONTROL" ]; then
    submit baseline 00:30:00 TAG=d12_baseline SKIP_PRETRAIN=1
fi
for mix in "${MIXES[@]}"; do
    [ -f "configs/mixtures/$mix.json" ] || { echo "no such mixture: configs/mixtures/$mix.json" >&2; exit 1; }
    submit "$mix" 01:30:00
done
