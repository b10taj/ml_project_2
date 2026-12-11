#!/bin/bash
# =============================================================================
# Pretraining-noise replicates (series B/C): the same d12 pretraining as the existing ablation runs, with a different
# init seed (NANOCHAT_SEED, default 42), each followed by the 2 frozen SFTs + evaluations.
# Question: how large is the base-model-to-base-model variation, and does web_heavy still beat the fineweb-only control?
# Existing seed-42 runs: d12_web_heavy and d12_baseline. Run from the repo root on the login node.
#
#   bash runs/abl/submit_replicates.sh                # seeds 43 and 44, web_heavy and control (4 jobs, ~50 min each)
#   bash runs/abl/submit_replicates.sh --dry-run
#   SEEDS="43" bash runs/abl/submit_replicates.sh     # fewer seeds
#
# Tags: d12_web_heavy_s43, d12_baseline_s43, ... Results in results/abl/ like the other runs.
# =============================================================================
set -e
DRY=""; [ "$1" = "--dry-run" ] && DRY=1
SEEDS="${SEEDS:-43 44}"
for seed in $SEEDS; do
    for mix in abl_web_heavy baseline; do
        tag="d12_${mix#abl_}_s${seed}"
        cmd=(env MIX="$mix" TAG="$tag" NANOCHAT_SEED="$seed" sbatch --job-name="rep_${mix#abl_}_s${seed}"
             --gpus=4 --cpus-per-task=32 --time=01:30:00 runs/slurm_kuma.sh runs/abl/abl_mix.sh)
        if [ -n "$DRY" ]; then echo "${cmd[@]}"; else "${cmd[@]}"; fi
    done
done
