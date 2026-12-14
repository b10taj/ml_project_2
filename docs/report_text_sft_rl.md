# Text for the report: SFT and RL ablations (Badis), ready to edit

Companion of `docs/report_text_pretraining.md` (Ilias). Full tables, generations and loss curves:
`docs/experiments.md`, `results/sweep/`, `results/inspect/`, `results/rl/`, `results/final/`. All numbers are on the
validation suite (638 problems), official solver, greedy decoding. Score = mean of the 4 subsets (mbpp_easy,
python_math, arithmetic, gsm8k_easy). Noise estimates and paired tests: `results/analysis/analysis.md`
(`scripts/analyze_results.py`).

## Setup paragraph

All SFT and RL ablations start from the same base model: nanochat's baseline d12 (fineweb only, 2,520 steps, 1.32B tokens,
C_pretrain = 1.022e18 = 34.1% of B). Only the SFT mixture (series A) or the RL dose (series R) changes between runs.
Evaluation is deterministic, but training is not bit-reproducible on GPU: the same SFT recipe run twice (3 recipes,
s12 to s14) gave scores 1.5 to 2.2 points apart, and up to 10 points apart on python_math. Sampling error alone is up to
3.5 points on one subset (91 to 200 problems). Over all 24 pairs of runs that share a base model (SFT or RL re-runs),
the standard deviation of one run is sigma_train = 1.18 points, and the problem-sampling standard error of one score is
about 1.3. We call a difference between two single runs on the same base significant only if its paired-bootstrap 95% CI
excludes 0 **and** it exceeds 2 x sqrt(2) x sigma_train = 3.3 points, and we repeated the key comparisons. Differences
between runs on *different* base models are noisier still (base-to-base sd about 2.5, see the pretraining section).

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

**Transfer to the final base.** On the d14 base, the same SFT and RL gave SFT 25.82 and RL 25.07 (-0.74, CI
[-4.2, 2.7], not significant). RL did what it did on d12 for math (arithmetic 19.0 to 37.0, gsm8k_easy 15.0 to 14.3), but
this time it cost code: python_math fell from 66.0 to 49.0 and mbpp_easy from 3.3 to 0 (49 python_math problems broken,
17 fixed). The RL outputs show the failure modes that on d12 had only appeared on mbpp_easy (where RL r2 left 61.5%
looping programs and the calculator token in 26%, at no cost since mbpp_easy was near 0 anyway): on d14 they reach
python_math, with 8.5% looping programs, 7% syntax errors and the calculator token `<|python_start|>` inside 7% of
the programs. Our reading: math-only RL rewards the calculator-style GSM8K answer, and the d14 model, which starts from a
stronger python_math (66 vs 64), has more to lose when that style leaks into code. The net effect on the score is within
noise, so we kept the pre-registered pipeline (SFT + RL 2e7) rather than choosing SFT only after seeing the result.
As a check we ran RL with half the dose (1e7 math tokens, Kuma job 5313217) on the same d14 SFT checkpoint, with the
decision rule fixed before the run: replace the submission only if it beats 25.07 (same evaluation) by more than 3.3
points. It scored 26.14 (python_math 62.0, mbpp_easy 2.2, arithmetic 22.0, gsm8k_easy 18.37): +1.07 over RL 2e7 and
+0.32 over SFT, both within noise, so the submission stayed unchanged. The half dose kept most of the code (python_math
-4 instead of -17) but also most of the arithmetic gain disappeared (+3 instead of +18): on d14 the trade-off between
arithmetic and python_math moves with the dose, and we found no dose that improves both.

## Final pipeline paragraph

`runs/experiment.sh` rebuilds the submitted model from scratch with no manual step: data build (`configs/data/team_v2.json`),
tokenizer, pretraining (d14, `final_web_heavy`, 4,603 steps, 2.41B tokens), SFT s15, RL 2e7 math, evaluation,
`check_flops`, `make_submission`, and evaluation of the packaged submission. We validated it end to end on the d12
baseline base (job 5252659): SFT 22.31, RL 23.37, packaged submission 23.87, C_total 1.13e18 (37.7% of B), status OK,
no data warnings. Final run (Kuma job 5280775, 4 x L40S, 2 h 21 min = 9.4 GPU-hours, every step succeeded): pretraining
4,603 steps in 109 min, minimum validation bpb 0.9459, `check_flops` within 1.9% of the measured FLOPs; SFT 25.82, RL
25.07, packaged submission **25.54** (python_math 49.0, mbpp_easy 0.0, arithmetic 37.5, gsm8k_easy 15.65; code 24.50, math
26.57). The 0.47-point gap between the RL evaluation and the packaged submission is two gsm8k_easy problems: the
training script evaluates on 4 GPUs, the packaged submission on one, and batched GPU arithmetic is not bit-identical.

| Stage | FLOPs | Share of B |
|---|---|---|
| C_pretrain (d14, 4,603 steps, 2.41B tokens) | 2.750e18 | 91.67% |
| C_SFT (s15) | 1.225e17 | 4.08% |
| C_RL (2e7 math tokens) | 3.327e16 | 1.11% |
| **C_total** | **2.906e18** | **96.86%** (status OK) |
| C_data (not in B) | 0 | rule-based filters only |

Inference (not charged): mean 241, max 665 tokens per problem (prompt included; allowance 16,384).

## Limitations paragraph

(1) Most SFT recipes were run once; only s12 to s14 and the RL optimum (r2/r6) were replicated. (2) All SFT and RL
choices were made on the d12 fineweb-only base and transferred unchanged to the final d14 base on the 60/20/20 mix. The
SFT transferred well (25.82, our best SFT score), the RL dose did not obviously: on d14 it traded python_math for
arithmetic with no net gain. (3) Our fineweb-only d12 base scores lower arithmetic than Ilias's base
of nominally the same configuration (15 to 19 vs 33 to 34 with the same SFT and script); running his script on our
checkpoint and data reproduced our numbers; the seed replicates later showed that separate pretraining runs of one recipe
differ by about 2.5 points, which explains the gap. (4) Selecting among about 20 configurations on the 638-problem
validation suite risks picking a lucky run; the hidden test suite may be lower.

## Compute table rows (exploration, not counted in B)

| Series | Runs | FLOPs |
|---|---|---|
| Series A: baseline pretraining | 1 | 1.022e18 |
| Series A: SFT (baseline, s0 to s16, s12 to s14 twice) | 18 | 9.162e17 |
| Control check (Ilias's script on our base) | 2 SFT | 1.13e17 |
| Series R: RL (r1 to r6) | 6 | 2.26e17 |
| `experiment.sh` dry run (SFT + RL) | 1 + 1 | 1.07e17 |
| RL 1e7 on the final d14 SFT (job 5313217) | 1 | 1.597e16 |
| **Total (Badis)** | | **2.400e18** (0.80 x B) |

GPU time for this part: about 22.3 GPU-hours (L40S), from `sacct`. The final run itself (counted in B): 9.4 GPU-hours.
