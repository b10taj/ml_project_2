#!/bin/bash
# =============================================================================
# runs/experiment.sh: rebuilds our SUBMITTED model from scratch (README §9), end to end, no manual steps.
#
#   data (team_v2) -> tokenizer (fixed) -> pretraining (d14) -> SFT (s15) -> RL (math) -> evaluation -> packaging
#   C_total ~ 2.75e18 + C_SFT ~1.2e17 + C_RL ~3.5e16 ~ 2.9e18 (~97% of B)
#
#   NPROC=4 bash runs/experiment.sh                                  # what the graders may re-run
#   sbatch --gpus=4 --cpus-per-task=32 --time=06:00:00 runs/slurm_kuma.sh runs/experiment.sh
#
# The defaults ARE the submitted recipe. The variables below only exist for testing the pipeline:
#   SKIP_PRETRAIN=1 DEPTH=12 TAG=d12_baseline OUT_TAG=d12_dryrun ...  # test SFT -> RL -> packaging on an existing base
#   DEPTH=4 ITERS=20 RL_MATH_TOKENS=1e5 TAG=d4_smoke ...    # tiny end-to-end smoke test (scores ~0)
# Build the data on the login node first (CPU, hours for the _xl sources), or the GPU job will do it:
#   python -m scripts.prepare_data --config configs/data/team_v2.json && python -m scripts.prepare_data --rl
#
# Pretraining (num GPUs) and SFT must use the same NPROC: SFT warm-starts the pretraining optimizer.
# Choices and evidence: docs/experiments.md (SFT: s15, RL: r2) and docs/experiments_report.md (pretraining).
# =============================================================================
set -e
set -o pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"

# ---- Pretraining: config B of docs/handoff_pretraining.md. web_heavy mix (.6 web / .2 math / .2 code, best of 11
# mixes, ahead of fineweb-only at all 4 depths) on the _xl sources; d14 = compute-optimal size extrapolated to the
# full budget (d12 is optimal at 1.02e18). 4603 steps x 524,288 tokens = 2.41B tokens, C_pretrain = 2.75e18 ----------
DATA_CONFIG="${DATA_CONFIG:-configs/data/team_v2.json}"
DEPTH="${DEPTH:-14}"
ITERS="${ITERS:-4603}"
PRETRAIN_MIX="${PRETRAIN_MIX:-configs/mixtures/final_web_heavy.json}"
DEVICE_BATCH="${DEVICE_BATCH:-32}"
# ---- SFT: s15 = GSM8K + MBPP (upsampled) + 340K TinyGSM problems (diversity > repetition, saturates ~340K) ----
SFT_MIX="${SFT_MIX:-gsm8k:16,mbpp:32,tinygsm_xl:0.5}"
# ---- RL: math only (GSM8K reward); arithmetic peaks at 2e7 tokens, more RL over-specialises (r2-r4) -------------
RL_MATH_TOKENS="${RL_MATH_TOKENS:-2e7}"
RL_CODE_TOKENS="${RL_CODE_TOKENS:-0}"

TAG="${TAG:-d${DEPTH}_final}"                            # base checkpoint tag
OUT_TAG="${OUT_TAG:-$TAG}"                               # SFT and RL checkpoint tag
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"                       # 1 = reuse the base checkpoint $TAG (testing only)
SUB_DIR="${SUB_DIR:-submission}"
RES="results/final"
mkdir -p "$NANOCHAT_BASE_DIR" "$RES"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

echo "=================== $OUT_TAG: d$DEPTH x $ITERS steps on $PRETRAIN_MIX | SFT $SFT_MIX | RL math $RL_MATH_TOKENS code $RL_CODE_TOKENS | NPROC=$NPROC"

# Step 1: data (dedup + decontamination + manifests; already-built sources are skipped by fingerprint)
python -m scripts.prepare_data --config "$DATA_CONFIG"
python -m scripts.prepare_data --rl

if [ -z "$SKIP_PRETRAIN" ]; then
    # Step 2: tokenizer (fixed, the same for every team)
    python -m scripts.tok_train

    # Step 3: pretraining
    $LAUNCH scripts.base_train $SEP \
        --depth="$DEPTH" --max-seq-len=1024 --window-pattern=L \
        --mixture="$PRETRAIN_MIX" \
        --num-iterations="$ITERS" \
        --device-batch-size="$DEVICE_BATCH" \
        --model-tag="$TAG" --run="$WANDB_RUN" 2>&1 | tee "$RES/${OUT_TAG}_pretrain.log"
fi

# Step 4: SFT (batch size and sequence length are inherited from the base checkpoint)
$LAUNCH scripts.chat_sft $SEP --model-tag="$TAG" --output-tag="$OUT_TAG" --mixture="$SFT_MIX" \
    --val-every=-1 --run="$WANDB_RUN"
$LAUNCH scripts.evaluate $SEP --model "sft:$OUT_TAG" --output "$RES/${OUT_TAG}_sft.json" \
    --save-outputs "$RES/${OUT_TAG}_sft.jsonl" | tee "$RES/${OUT_TAG}_sft.txt"

# Step 5: RL
$LAUNCH scripts.chat_rl $SEP --model-tag="$OUT_TAG" --output-tag="$OUT_TAG" \
    --math-tokens="$RL_MATH_TOKENS" --code-tokens="$RL_CODE_TOKENS" --run="$WANDB_RUN"

# Step 6: evaluation on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model "rl:$OUT_TAG" --output "$RES/${OUT_TAG}_rl.json" \
    --save-outputs "$RES/${OUT_TAG}_rl.jsonl" | tee "$RES/${OUT_TAG}_rl.txt"

# Step 7: packaging + the graders' checks (the how_used / notes of the data card come from configs/data_card.json)
python -m scripts.check_flops --depth "$DEPTH" | tee "$RES/${OUT_TAG}_check_flops.txt"
python -m scripts.make_submission --model "rl:$OUT_TAG" --runner runs/experiment.sh --out "$SUB_DIR" \
    --data-card "${DATA_CARD:-configs/data_card.json}" \
    | tee "$RES/${OUT_TAG}_make_submission.txt"
python -m scripts.evaluate --submission "$SUB_DIR" | tee "$RES/${OUT_TAG}_submission_eval.txt"
