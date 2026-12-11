# Text for the report: SFT and RL ablations (Badis), ready to edit

Companion of `docs/report_text_pretraining.md` (Ilias). Full tables, generations and loss curves:
`docs/experiments.md`, `results/sweep/`, `results/inspect/`, `results/rl/`, `results/final/`. All numbers are on the
validation suite (638 problems), official solver, greedy decoding. Score = mean of the 4 subsets (mbpp_easy,
python_math, arithmetic, gsm8k_easy). Final-run numbers are marked TODO until job 5280775 finishes.

## Setup paragraph

All SFT and RL ablations start from the same base model: nanochat's baseline d12 (fineweb only, 2,520 steps, 1.32B tokens,
C_pretrain = 1.022e18 = 34.1% of B). Only the SFT mixture (series A) or the RL dose (series R) changes between runs.
Evaluation is deterministic, but training is not bit-reproducible on GPU: the same SFT recipe run twice (3 recipes,
s12 to s14) gave scores 1.5 to 2.2 points apart, and up to 10 points apart on python_math. Sampling error alone is up to
3.5 points on one subset (91 to 200 problems). We therefore treat score differences below about 3 points as not
significant and repeated the key comparisons.

## SFT paragraph (hypotheses H9 to H13)

The baseline SFT recipe (GSM8K x4, MBPP x8, TinyGSM 21K x1, SmolTalk x1) scored 7.0 (reproduced: 7.35). We hypothesised
that general chat data dilutes the task data (H9), that SFT is too short (H10), that more *unique* synthetic problems beat
repeating the same ones (H11), that prose-style math reasoning (MetaMathQA) helps word problems (H12), and that extra
Python instruction data (Magicoder) helps mbpp (H13).
H9 held: at equal FLOPs, removing SmolTalk raised arithmetic from 1.5 to 15.5. Reading the generations shows why: with
SmolTalk the model answers "What is 34 plus 35?" in chat style and does mental math; without it, it answers in GSM8K
style and calls the calculator. H10 was rejected as stated: repeating every source 2x helped slightly (8.7, within noise)
and 4x hurt (6.0), because TinyGSM repeated 4 times makes python_math answers loop. H11 held strongly: at the same FLOPs
and steps, 84K unique TinyGSM problems instead of 21K seen 4 times raised python_math from 17.0 to 39.5 (+22.5, about 6
standard errors); more unique problems kept paying (168K/200K: about 18.5, mean of 2 runs each) until about 340K
(s15: 22.17; 679K, s16: 22.14 for twice the SFT compute). H12 was rejected: MetaMathQA raised gsm8k_easy (4.1 to 11.6) but
collapsed arithmetic (13 to 1), because the model copies its prose template ("The answer is: X") and stops using the
calculator; even 5K rows lowered arithmetic. H13 was rejected: Magicoder changed nothing beyond noise for +60% SFT compute.
mbpp_easy stayed at 0 to 2% in every SFT run; the generations have the right format but wrong code (signatures that do not
match the test call, undefined variables), so the missing skill is Python knowledge from pretraining, not formatting.
**Chosen SFT (s15): GSM8K x16, MBPP x32, 340K unique TinyGSM problems, no chat data, 2.8% of B at d12; 22.17, +15 points
over the baseline SFT on the same base model.**

## RL paragraph (hypotheses H14 and H15)

We hypothesised that RL with nanochat's verifiable rewards improves on s15 (H14) and that the code reward helps the code
subsets (H15). Math-only RL (GSM8K reward, 2e7 tokens, 0.8% of B) raised the score from 22.17 to 25.72 (replicate: 25.63),
almost entirely through arithmetic (12 to 27/28.5, about 4 standard errors); python_math was unchanged. H15 was rejected:
splitting the same budget between math and code (1e7 + 1e7) scored 23.88 and did not move mbpp_easy or python_math. The
dose curve has a clear optimum (Figure TODO): 0 tokens 22.17, 1e7 23.30, 2e7 25.72 and 25.63, 4e7 24.03, 8e7 22.70.
Past 2e7 tokens gsm8k_easy keeps rising slowly (10.9 to 14.3) but arithmetic falls back (27 to 14.5): RL on word problems
over-specialises and erodes the bare-arithmetic skill that TinyGSM SFT gave. RL from a fixed SFT checkpoint is much
less noisy than SFT (r2 and r6 within 0.1 point), but the RL gain depends on the SFT checkpoint: re-running s15 SFT
(22.31) and the same RL gave only +1.1 (23.37). **Chosen RL: 2e7 math tokens, 0 code.**

## Final pipeline paragraph

`runs/experiment.sh` rebuilds the submitted model from scratch with no manual step: data build (`configs/data/team_v2.json`),
tokenizer, pretraining (d14, `final_web_heavy`, 4,603 steps, 2.41B tokens), SFT s15, RL 2e7 math, evaluation,
`check_flops`, `make_submission`, and evaluation of the packaged submission. We validated it end to end on the d12
baseline base (job 5252659): SFT 22.31, RL 23.37, packaged submission 23.87, C_total 1.13e18 (37.7% of B), status OK,
no data warnings. Final run (job 5280775): SFT TODO, RL TODO, submission TODO, C_total TODO (expected about 2.9e18,
97% of B).

## Limitations paragraph

(1) Most SFT recipes were run once; only s12 to s14 and the RL optimum (r2/r6) were replicated. (2) All SFT and RL
choices were made on the d12 fineweb-only base and transferred unchanged to the final d14 base on the 60/20/20 mix; the
optimal SFT size and RL dose could differ there. (3) Our fineweb-only d12 base scores lower arithmetic than Ilias's base
of nominally the same configuration (15 to 19 vs 33 to 34 with the same SFT and script); running his script on our
checkpoint and data reproduced our numbers, so the gap comes from the checkpoint or the built data and is unexplained.
(4) Selecting among about 20 configurations on the 638-problem validation suite risks picking a lucky run; the hidden
test suite may be lower.

## Compute table rows (exploration, not counted in B)

| Series | Runs | FLOPs |
|---|---|---|
| Series A: baseline pretraining | 1 | 1.022e18 |
| Series A: SFT (baseline, s0 to s16, s12 to s14 twice) | 18 | 9.162e17 |
| Control check (Ilias's script on our base) | 2 SFT | 1.13e17 |
| Series R: RL (r1 to r6) | 6 | 2.26e17 |
| `experiment.sh` dry run (SFT + RL) | 1 + 1 | 1.07e17 |
| **Total (Badis)** | | **2.384e18** (0.79 x B) |

GPU time for this part: about 21.6 GPU-hours (L40S), from `sacct`.
