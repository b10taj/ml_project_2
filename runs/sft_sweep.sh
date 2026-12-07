#!/bin/bash
# =============================================================================
# SFT mixture sweep on an EXISTING base checkpoint (exploration only, not a submission).
# Each variant costs ~1-5% of B and a few minutes on 4 GPUs, so we can compare SFT recipes cheaply.
#
#   sbatch --gpus=4 --cpus-per-task=32 --time=02:00:00 runs/slurm_kuma.sh runs/sft_sweep.sh
#   ONLY=s0_ref,s3_meta sbatch ... runs/slurm_kuma.sh runs/sft_sweep.sh     # a subset of the variants
#
# Needs: the base checkpoint $BASE_TAG, trained on the SAME number of GPUs (the SFT warm-starts its optimizer),
# and the SFT sources of configs/data/team_v1.json built beforehand on the login node.
# Results: results/sweep/<tag>.txt, and a summary table at the end of the log.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
NPROC="${NPROC:-1}"
BASE_TAG="${BASE_TAG:-d12_baseline}"
ONLY="${ONLY:-}"
source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

NAMES=(
    s0_ref          # the baseline SFT again: measures run-to-run noise (baseline gave 7.02)
    s1_nochat       # no smoltalk: does general chat help or hurt?
    s2_2x           # every source twice: is SFT too short?
    s6_4x           # math/code sources 4x (smoltalk 1x): is SFT still too short at 2x?
    s7_nochat_long  # no smoltalk but ~same FLOPs as s0: does chat content matter, or only the number of steps?
    s8_tgbig        # = s7 but ~84K UNIQUE TinyGSM problems instead of 21K seen 4x: does repetition hurt python_math?
    s9_meta         # s8 + MetaMathQA 30K (GSM8K-style reasoning)
    s10_magic       # s8 + Magicoder (Python functions, for mbpp)
    s11_all         # s8 + MetaMathQA + Magicoder
    s12_tg2x        # s8 with 2x more unique TinyGSM (~168K): does diversity keep paying?
    s13_tgfull      # s8 with all 200K TinyGSM built
    s14_meta_small  # s8 + a small MetaMathQA dose (5K): gsm8k gain without killing arithmetic?
    s15_tgxl_half   # TinyGSM diversity, continued: ~half of the whole first shard (~350K problems)
    s16_tgxl_full   # the whole first shard of TinyGSM (~700K problems)
)
MIXES=(
    "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
    "gsm8k:4,mbpp:8,tinygsm:1"
    "gsm8k:8,mbpp:16,tinygsm:2,smoltalk:1"
    "gsm8k:16,mbpp:32,tinygsm:4,smoltalk:1"
    "gsm8k:16,mbpp:32,tinygsm:4"
    "gsm8k:16,mbpp:32,tinygsm_big:0.42"
    "gsm8k:16,mbpp:32,tinygsm_big:0.42,metamathqa:0.3"
    "gsm8k:16,mbpp:32,tinygsm_big:0.42,magicoder:1"
    "gsm8k:16,mbpp:32,tinygsm_big:0.42,metamathqa:0.3,magicoder:1"
    "gsm8k:16,mbpp:32,tinygsm_big:0.84"
    "gsm8k:16,mbpp:32,tinygsm_big:1"
    "gsm8k:16,mbpp:32,tinygsm_big:0.42,metamathqa:0.05"
    "gsm8k:16,mbpp:32,tinygsm_xl:0.5"
    "gsm8k:16,mbpp:32,tinygsm_xl:1"
)

mkdir -p results/sweep
for i in "${!NAMES[@]}"; do
    name="${NAMES[$i]}"; mix="${MIXES[$i]}"
    if [ -n "$ONLY" ] && [[ ",$ONLY," != *",$name,"* ]]; then continue; fi
    tag="${BASE_TAG}_${name}"
    echo "=================== $tag: $mix"
    $LAUNCH scripts.chat_sft $SEP --model-tag="$BASE_TAG" --output-tag="$tag" --mixture="$mix" --val-every=-1
    $LAUNCH scripts.evaluate $SEP --model "sft:$tag" --output "results/sweep/$tag.json" \
        --save-outputs "results/sweep/$tag.jsonl" | tee "results/sweep/$tag.txt"
done

echo "=================== SUMMARY (base: $BASE_TAG)"
for f in results/sweep/${BASE_TAG}_*.txt; do
    echo "--- $(basename "$f" .txt)"
    grep -E "code/|math/|FINAL SCORE|C_SFT" "$f" | grep -v "family"
done
