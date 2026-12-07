#!/bin/bash
# Re-evaluate existing checkpoints and save every generated answer (for error analysis), no training.
#   MODELS="sft:d12_baseline_s0_ref sft:d12_baseline_s1_nochat" sbatch --gpus=4 --cpus-per-task=32 --time=00:20:00 \
#       runs/slurm_kuma.sh runs/eval_outputs.sh
# Writes results/outputs/<name>.json (scores) and results/outputs/<name>.jsonl (one line per problem, with "output").
set -e
export OMP_NUM_THREADS=1
NPROC="${NPROC:-1}"
source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
mkdir -p results/outputs
for model in ${MODELS:?set MODELS, e.g. MODELS=\"sft:d12_baseline\"}; do
    name="${model//:/_}"
    echo "=================== $model"
    $LAUNCH scripts.evaluate $SEP --model "$model" --output "results/outputs/$name.json" --save-outputs "results/outputs/$name.jsonl"
done
