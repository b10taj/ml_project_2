#!/bin/bash
# =============================================================================
# Model-size ablation (series C): submit the depth sweeps to SLURM (Kuma). Run from the repo root, on the login node.
#
#   bash runs/abl/submit_size.sh proxy                       # stage 1: iso-FLOP at 1.022e18 (= the d12 mix ablations)
#   bash runs/abl/submit_size.sh proxy abl_web_heavy         # only one mixture ("baseline" = fineweb only)
#   bash runs/abl/submit_size.sh full final_web_heavy d12 d14   # stage 2: C_pretrain = 2.75e18, only depths 12 and 14
#   bash runs/abl/submit_size.sh --dry-run proxy             # print the sbatch commands only
#   (a dNN argument keeps only that depth; no dNN = every depth of the stage)
#
# Batch size is 512 sequences (524,288 tokens) for d10 to d16 (base_train's auto rule), so steps = C / (F x 524,288)
# with F = 6N + 12 n d T. The step counts below come from that formula and are checked by the ledger of the first
# job (C_pretrain in results/abl/<tag>_sft1.txt must be within 0.1% of the target).
# The d12 points of stage 1 already exist (tags d12_baseline, d12_web_heavy); stage 1 adds d10, d14, d16.
# =============================================================================
set -e
DRY=""; STAGE=""; MIXES=(); ONLY=()
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        proxy|full) STAGE="$a" ;;
        d[0-9]*) ONLY+=("${a#d}") ;;
        *) MIXES+=("$(basename "${a%.json}")") ;;
    esac
done
[ -n "$STAGE" ] || { echo "usage: $0 [--dry-run] proxy|full [mixture ...]" >&2; exit 1; }
[ ${#MIXES[@]} -gt 0 ] || MIXES=(baseline abl_web_heavy)

if [ "$STAGE" = "proxy" ]; then
    DEPTHS=(10 14 16);  ITERSS=(3905 1711 1211); TIME=01:30:00; SUFFIX=""        # C_pretrain = 1.022e18 (34.1% of B)
else
    DEPTHS=(12 14 16);  ITERSS=(6778 4603 3257); TIME=03:30:00; SUFFIX="_full"   # C_pretrain = 2.75e18 (91.7% of B)
fi

for mix in "${MIXES[@]}"; do
    [ -f "configs/mixtures/$mix.json" ] || { echo "no such mixture: configs/mixtures/$mix.json" >&2; exit 1; }
    for i in "${!DEPTHS[@]}"; do
        depth="${DEPTHS[$i]}"; iters="${ITERSS[$i]}"
        if [ ${#ONLY[@]} -gt 0 ] && [[ ! " ${ONLY[*]} " =~ " $depth " ]]; then continue; fi
        tag="d${depth}_${mix#abl_}${SUFFIX}"
        cmd=(env MIX="$mix" DEPTH="$depth" ITERS="$iters" TAG="$tag" sbatch --job-name="sz_${depth}_${mix#abl_}${SUFFIX}"
             --gpus=4 --cpus-per-task=32 --time="$TIME" runs/slurm_kuma.sh runs/abl/abl_mix.sh)
        if [ -n "$DRY" ]; then echo "${cmd[@]}"; else "${cmd[@]}"; fi
    done
done
