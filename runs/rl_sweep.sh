#!/bin/bash
# =============================================================================
# RL on an EXISTING SFT checkpoint (exploration only, not a submission).
#
#   SFT_TAG=d12_baseline_s15_tgxl_half sbatch --gpus=4 --cpus-per-task=32 --time=02:00:00 \
#       runs/slurm_kuma.sh runs/rl_sweep.sh
#   ONLY=r1_math ...      # a subset of the variants
#
# Needs: the RL problems built once on the login node (prepare_data --rl).
# Results: results/rl/<tag>.txt|json|jsonl
# =============================================================================
set -e
export OMP_NUM_THREADS=1
NPROC="${NPROC:-1}"
SFT_TAG="${SFT_TAG:-d12_baseline_s15_tgxl_half}"
ONLY="${ONLY:-}"
source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

NAMES=(
    r1_both     # 1e7 math + 1e7 code tokens (~0.7% of B): does RL help at all?
    r2_math     # 2e7 math only: GSM8K reward for gsm8k_easy / arithmetic
    r3_math4e7  # r2 x2 tokens: does math RL keep paying?
    r4_math8e7  # r2 x4 tokens (~3.2% of B)
    r5_math1e7  # r2 /2: is the arithmetic peak below 2e7?
    r6_math2e7b # replicate of r2 (noise)
)
MIXES=(
    "1e7 1e7"
    "2e7 0"
    "4e7 0"
    "8e7 0"
    "1e7 0"
    "2e7 0"
)

mkdir -p results/rl
for i in "${!NAMES[@]}"; do
    name="${NAMES[$i]}"; read -r math code <<< "${MIXES[$i]}"
    if [ -n "$ONLY" ] && [[ ",$ONLY," != *",$name,"* ]]; then continue; fi
    tag="${SFT_TAG}_${name}"
    echo "=================== $tag: math $math, code $code"
    $LAUNCH scripts.chat_rl $SEP --model-tag="$SFT_TAG" --output-tag="$tag" --math-tokens="$math" --code-tokens="$code"
    $LAUNCH scripts.evaluate $SEP --model "rl:$tag" --output "results/rl/$tag.json" \
        --save-outputs "results/rl/$tag.jsonl" | tee "results/rl/$tag.txt"
done
