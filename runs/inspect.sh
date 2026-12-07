#!/bin/bash
# Print full generations (reasoning + tool calls) of several SFT models on a few val problems. Exploration only.
#   MODELS="d12_baseline_s0_ref d12_baseline_s7_nochat_long" SUBSETS="arithmetic python_math" N=6 \
#       sbatch --time=00:20:00 runs/slurm_kuma.sh runs/inspect.sh
set -e
source .venv/bin/activate
MODELS="${MODELS:-d12_baseline_s0_ref d12_baseline_s7_nochat_long}"
SUBSETS="${SUBSETS:-arithmetic python_math}"
N="${N:-6}"
mkdir -p results/inspect
for m in $MODELS; do
    for s in $SUBSETS; do
        python -m scripts.inspect_generations --model "sft:$m" --subset "$s" -n "$N" > "results/inspect/${m}_${s}.txt"
        echo "wrote results/inspect/${m}_${s}.txt ($(grep -c 'correct=True' "results/inspect/${m}_${s}.txt")/$N correct)"
    done
done
