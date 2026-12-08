#!/bin/bash
# Summarize the mix ablations: the 4 subset scores, the final score and the budget lines of every
# results/abl/*_sft*.txt, and the last step (with the per-source epoch counters) of every pretraining log.
# Run from the repo root.
for f in results/abl/*_sft*.txt; do
    [ -f "$f" ] || { echo "no results yet in results/abl/"; break; }
    echo "--- $(basename "$f" .txt)"
    grep -E "code/|math/|FINAL SCORE|C_pretrain|C_SFT" "$f" | grep -v "family"
done
for f in results/abl/*_pretrain.log; do
    [ -f "$f" ] || continue
    echo "--- $(basename "$f" _pretrain.log) pretraining"
    grep -E "^step " "$f" | tail -1
    grep -E "Minimum validation bpb" "$f"
done
