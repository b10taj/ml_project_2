#!/bin/bash
# =============================================================================
# Pretraining ablation of the data mix and of the model size (exploration only, not a submission).
# One run = pretrain a d$DEPTH on configs/mixtures/$MIX.json  ->  SFT with the FROZEN SFT recipe (SFT_RUNS times,
# to measure the GPU non-determinism)  ->  official evaluation with saved outputs.
# Only the pretraining mixture changes between runs; model, steps, seed and SFT stay the same.
#
#   MIX=abl_balanced sbatch --job-name=abl_balanced --gpus=4 --cpus-per-task=32 --time=01:30:00 \
#       runs/slurm_kuma.sh runs/abl/abl_mix.sh
#   bash runs/abl/submit.sh                      # submit every abl_*.json mixture (see that script)
#   bash runs/abl/submit.sh --control            # fineweb-only control: re-SFT of the existing d12_baseline
#
# Variables (all optional except MIX):
#   MIX            mixture name = configs/mixtures/$MIX.json
#   DEPTH          model depth (default 12; width = 64 x depth). For any other depth, ITERS is required
#                  (see runs/abl/submit_size.sh for the iso-FLOP step counts)
#   TAG            base checkpoint tag (default d<DEPTH>_<MIX without the abl_ prefix>)
#   SKIP_PRETRAIN  1 = reuse the existing base checkpoint $TAG
#   SFT_MIX        the frozen SFT recipe (agree on it with the SFT owner before launching!)
#   SFT_RUNS       number of SFT + eval repetitions on the same base model (default 2)
#   ITERS          pretraining steps (default 2520 = 1.32B tokens, the baseline d12)
#   DBS            per-GPU micro-batch in sequences (default 32; lower it on out-of-memory)
#   OUT            results directory (default results/abl)
#
# Needs: the sources of the mixture built on the login node (prepare_data --config configs/data/team_v1.json),
# and the same number of GPUs for pretraining and SFT (SFT warm-starts its optimizer): run this whole script as one job.
# Results: results/abl/<tag>_pretrain.log, results/abl/<tag>_sft<i>.{txt,json,jsonl}
# =============================================================================
set -e
set -o pipefail
export OMP_NUM_THREADS=1
NPROC="${NPROC:-1}"
MIX="${MIX:?set MIX=<mixture name>, e.g. MIX=abl_balanced}"
DEPTH="${DEPTH:-12}"
TAG="${TAG:-d${DEPTH}_${MIX#abl_}}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"
if [ "$DEPTH" = "12" ]; then ITERS="${ITERS:-2520}"; else ITERS="${ITERS:?DEPTH=$DEPTH needs ITERS (steps of 524,288 tokens)}"; fi
DBS="${DBS:-32}"
SFT_MIX="${SFT_MIX:-gsm8k:16,mbpp:32,tinygsm_big:1}"
SFT_RUNS="${SFT_RUNS:-2}"
MIX_FILE="configs/mixtures/${MIX}.json"
OUT="${OUT:-results/abl}"
source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
mkdir -p "$OUT"

[ -f "$MIX_FILE" ] || { echo "ERROR: $MIX_FILE not found" >&2; exit 1; }

# Fail early if a source of the mixture has not been built
python - "$MIX_FILE" "$SKIP_PRETRAIN" <<'EOF'
import sys
from nanochat.dataset import load_mixture, list_sources
mix_file, skip_pretrain = sys.argv[1:3]
if not skip_pretrain:
    missing = [n for n, _ in load_mixture(mix_file) if n not in set(list_sources())]
    if missing:
        sys.exit(f"ERROR: pretraining sources not built: {missing}. Run prepare_data on the login node first.")
print("mixture sources OK:", sorted(n for n, _ in load_mixture(mix_file)))
EOF

echo "=================== $TAG: mixture $MIX_FILE, $ITERS steps, SFT '$SFT_MIX' x $SFT_RUNS, NPROC=$NPROC"
cat "$MIX_FILE"

if [ -z "$SKIP_PRETRAIN" ]; then
    # Same arguments as runs/baseline.sh, only --mixture and --model-tag differ
    $LAUNCH scripts.base_train $SEP \
        --depth="$DEPTH" --max-seq-len=1024 --window-pattern=L \
        --mixture="$MIX_FILE" \
        --num-iterations="$ITERS" \
        --device-batch-size="$DBS" \
        --model-tag="$TAG" 2>&1 | tee "$OUT/${TAG}_pretrain.log"
fi

for i in $(seq 1 "$SFT_RUNS"); do
    sft_tag="${TAG}_sft${i}"
    echo "=================== SFT $sft_tag: $SFT_MIX"
    $LAUNCH scripts.chat_sft $SEP --model-tag="$TAG" --output-tag="$sft_tag" --mixture="$SFT_MIX" \
        --device-batch-size="$DBS" --val-every=-1
    $LAUNCH scripts.evaluate $SEP --model "sft:$sft_tag" --output "$OUT/$sft_tag.json" \
        --save-outputs "$OUT/$sft_tag.jsonl" | tee "$OUT/$sft_tag.txt"
done
