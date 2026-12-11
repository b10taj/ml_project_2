# Experiment log

Validation suite (`data/val`, 638 problems), official solver (greedy, 512 tokens). Score = mean of the 4 subsets.
Noise: evaluation is deterministic (greedy), but **training is not** (GPU non-determinism): the same SFT recipe run
twice (s12-s14, jobs 5223858 and 5223905) gave scores 19.53/17.87, 17.21/19.45, 12.64/14.14 (differences 1.5-2.2) and
python_math up to 10 points apart (s14: 34.0/44.0). So **score differences below ~3 points are not significant**;
key comparisons need 2 runs. Sampling error alone: up to ~3.5 points on a subset (n = 91-200).

## SFT ablations on the baseline base model (`d12_baseline`, 4x L40S, `runs/sft_sweep.sh`)

Base model: d12, fineweb only, 2520 steps, C_pretrain = 1.022e18 (34.1% of B). Only the SFT mixture changes.

Where things are: this file (curated table + findings); raw results in `results/` (in git, committed from Kuma):
`sweep/<tag>.txt|json|jsonl` (scores, ledger, every generation), `inspect/` (full generations), `logs/` (SLURM logs
with the training loss curves). Jobs: sweep s0-s2 5223287, inspect 5223606, sweep s8-s11 5223760, s12-s14 twice
5223858 + 5223905 (the files in `results/sweep/` are from the second run).

**Exploration compute so far** (training FLOPs, for the report): baseline pretraining 1.022e18 + 18 SFT runs
(baseline, s0-s2, s6-s16, s12-s14 again) 9.162e17 + 2 SFT runs of the control check (abl_check) 1.13e17 + 6 RL runs
(r1-r6) 2.26e17 + the experiment.sh dry run (SFT + RL) 1.07e17 = **2.384e18** (smoke test and evaluation negligible;
Ilias's series B is in docs/experiments_report.md).

| Tag | SFT mixture (source:epochs) | Hypothesis | mbpp | py_math | arith | gsm8k | Score | C_SFT (% B) |
|---|---|---|---|---|---|---|---|---|
| baseline | gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1 | reproduce | 0.0 | 23.0 | 1.0 | 4.1 | 7.02 | 1.14 |
| s0_ref | same | noise | 0.0 | 24.5 | 1.5 | 3.4 | 7.35 | 1.14 |
| s1_nochat | gsm8k:4,mbpp:8,tinygsm:1 | does chat help? | 0.0 | 1.0 | 14.0 | 2.7 | 4.43 | 0.28 |
| s2_2x | gsm8k:8,mbpp:16,tinygsm:2,smoltalk:1 | SFT too short? | 0.0 | 27.5 | 2.5 | 4.8 | 8.69 | 1.42 |
| s6_4x | gsm8k:16,mbpp:32,tinygsm:4,smoltalk:1 | even longer? | 2.2 | 14.0 | 2.5 | 5.4 | 6.03 | 1.99 |
| s7_nochat_long | gsm8k:16,mbpp:32,tinygsm:4 | no chat at equal FLOPs (= s0) | 1.1 | 17.0 | 15.5 | 4.1 | 9.42 | 1.14 |
| s8_tgbig | gsm8k:16,mbpp:32,tinygsm_big:0.42 | ~84K unique TinyGSM instead of 21K x4 (= s7 FLOPs) | 1.1 | 39.5 | 13.0 | 4.1 | **14.42** | 1.14 |
| s9_meta | s8 + metamathqa:0.3 (30K) | GSM8K-style reasoning | 1.1 | 41.0 | 1.0 | 11.6 | 13.67 | 1.31 |
| s10_magic | s8 + magicoder:1 (38K) | Python functions for mbpp | 2.2 | 36.0 | 16.0 | 6.1 | 15.08 | 1.81 |
| s11_all | s8 + metamathqa:0.3 + magicoder:1 | both | 1.1 | 36.5 | 3.0 | 7.5 | 12.02 | 1.99 |
| s12_tg2x | gsm8k:16,mbpp:32,tinygsm_big:0.84 | more unique TinyGSM (~168K) | 0.0 | 47.0 / 52.0 | 17.0 / 18.5 | 7.5 | 17.87 / 19.53 | 1.68 |
| s13_tgfull | gsm8k:16,mbpp:32,tinygsm_big:1 | all 200K TinyGSM built | 0.0 | 52.0 / 48.5 | 19.0 / 12.0 | 6.8 | 19.45 / 17.21 | 1.88 |
| s14_meta_small | s8 + metamathqa:0.05 (5K) | small MetaMathQA dose | 1.1 | 44.0 / 34.0 | 6.0 / 10.0 | 5.4 | 14.14 / 12.64 | 1.16 |
| s15_tgxl_half | gsm8k:16,mbpp:32,tinygsm_xl:0.5 | ~340K unique TinyGSM | 1.1 | 64.0 | 12.0 | 11.6 | **22.17** | 2.77 |
| s16_tgxl_full | gsm8k:16,mbpp:32,tinygsm_xl:1 | all 679K TinyGSM of shard 1 | 2.2 | 63.0 | 14.5 | 8.8 | 22.14 | 4.98 |

Findings so far:
- s1's python_math collapse is mostly *too few SFT steps* (smoltalk is ~75% of the SFT tokens): its python_math
  outputs loop (`x = 65` repeated) until the 512-token limit.
- At equal FLOPs (s7 vs s0), removing smoltalk raises arithmetic 1.5 -> 15.5 (far above noise) and lowers python_math.
  Checked with `runs/inspect.sh` (full generations, `results/inspect/`): on "What is 34 plus 35?",
  - s0 answers in **smoltalk style** ("To find the value of ... we need to add 35 to both sides"), never calls the
    calculator, and does wrong mental math (70 - 20 = 0.7) or loops (`753 + 798 = 753 + 798 = ...`);
  - s7 answers in **GSM8K style**, calls the calculator and gets the right number
    (`<|python_start|>34+35<|python_end|><|output_start|>69<|output_end|>`), but then keeps inventing a word problem
    ("Dividing both sides by 7, we get the new number of people = 7 #### 7").
  So a bare arithmetic question looks like a chat question to s0 (it copies the chat style), and like a GSM8K problem
  to s7. No SFT source has *short* questions with *short* tool-using answers: the remaining arithmetic errors are the
  model not stopping after the first calculation.
- Repeating TinyGSM 4x (s6, s7) hurts python_math vs 1-2x (s0, s2): overfitting / repetition loops.
  Confirmed by s8: same FLOPs and same steps as s7, but ~84K *unique* TinyGSM problems instead of 21K seen 4 times:
  python_math 17.0 -> 39.5 (+22.5 points, ~6 standard errors), the other subsets unchanged within noise.
  **At a fixed SFT budget, data diversity beats repetition.**
- MetaMathQA (s9 vs s8): gsm8k_easy 4.1 -> 11.6 (+7.5, ~3 standard errors) but arithmetic 13.0 -> 1.0. Same pattern
  as smoltalk: a source that answers in prose without the calculator ("The answer is: X") makes the model stop
  using the tool on bare arithmetic questions (s11 too: arithmetic 3.0). **Confirmed** by `runs/inspect.sh`
  (job 5224173, `results/inspect/d12_baseline_s9_meta_arithmetic.txt`): on "What is 34 plus 35?" s9 copies the
  MetaMathQA template ("Let's assume the number of ... is x", invented algebra, "The answer is: 1"), with no
  calculator call in any of the 5 samples.
- mbpp_easy stays at 0-2% in every run. Full generations (s8, `results/inspect/d12_baseline_s8_tgbig_mbpp_easy.txt`):
  the **format is right** (```python block, correct function name, MBPP style `test_tup`/`res`) but the **code is
  wrong**: the signature often does not match the test call (`insert_element(test_tup)` for a 2-argument call,
  `check_type(test_str, K)` for a 1-argument call), undefined variables (`n`, `l`), nonsense logic. So it is not a
  formatting problem that SFT can fix: the base model (fineweb only, no code) does not know enough Python. Magicoder
  in SFT did not help (s10). This points to **code in the pretraining mixture** (codeparrot).
- Magicoder (s10 vs s8): every change within noise (score 15.08 vs 14.42), mbpp still ~2%, for +60% SFT compute.
- More unique TinyGSM pays (s8 -> s12/s13: 84K -> 168K/200K problems): python_math 39.5 -> ~50, score 14.4 -> ~18.5
  (mean of 2 runs each), for +0.6% of B. s12 vs s13 is within noise (168K vs 200K). Next: the whole first shard
  (~700K, `tinygsm_xl`, s15-s16), to see where it saturates.
- TinyGSM saturates around 340K problems: s15 (340K) 22.17 vs s16 (679K) 22.14, so doubling the SFT compute
  (2.8% -> 5.0% of B) buys nothing. **Best SFT recipe so far: s15** (`gsm8k:16,mbpp:32,tinygsm_xl:0.5`), +15 points over
  the baseline SFT (7.0) on the same base model.
- **Control gap with Ilias's series B** (his d12_baseline control: arithmetic 34/33, score 24.19/22.36; ours with
  the same SFT recipe s13: arithmetic 19/12, score 19.45/17.21). Ilias's exact script (`runs/abl/abl_mix.sh`) run on
  *our* checkpoint and data (job abl_check, `results/abl_check/`): arithmetic 18.5/15.5, score 20.22/17.96. So the
  script is not the cause; the gap comes from his checkpoint or his built data (md5 check pending with Ilias). Our
  6 control-recipe runs on our base (s12, s13, abl_check, x2 each) average 18.7.
- 5K MetaMathQA rows (s14, 2 runs) lower arithmetic (13 -> 6/10) with no gsm8k gain: we drop MetaMathQA.

## RL on the best SFT model (`d12_baseline_s15_tgxl_half`, `runs/rl_sweep.sh`, results in `results/rl/`)

| Tag | RL tokens (math / code) | mbpp | py_math | arith | gsm8k | Score | C_RL (% B) |
|---|---|---|---|---|---|---|---|
| s15 (no RL) | - | 1.1 | 64.0 | 12.0 | 11.6 | 22.17 | 0 |
| r1_both | 1e7 / 1e7 | 2.2 | 62.0 | 24.5 | 6.8 | 23.88 | 0.79 |
| r2_math | 2e7 / 0 | 0.0 | 65.0 | 27.0 | 10.9 | **25.72** | 0.80 |
| r3_math4e7 | 4e7 / 0 | 0.0 | 64.0 | 18.5 | 13.6 | 24.03 | 1.69 |
| r4_math8e7 | 8e7 / 0 | 0.0 | 62.0 | 14.5 | 14.3 | 22.70 | 3.09 |
| r5_math1e7 | 1e7 / 0 | 1.1 | 61.5 | 17.0 | 13.6 | 23.30 | 0.38 |
| r6_math2e7b (= r2) | 2e7 / 0 | 0.0 | 64.5 | 28.5 | 9.5 | **25.63** | 0.79 |

- RL works and is cheap: math-only RL (GSM8K reward) raises arithmetic 12 -> 27 (+15, ~4 standard errors) for 0.8%
  of B, python_math unchanged. Code RL (r1) brings nothing on python_math or mbpp at this dose. Single runs.
- More math RL is worse: arithmetic peaks at 2e7 tokens (27) then falls back (18.5, 14.5) while gsm8k_easy keeps
  rising slowly (10.9 -> 14.3). RL on GSM8K over-specialises to word problems and erodes the bare-arithmetic skill
  that SFT on TinyGSM gave.
- 2e7 math tokens is the optimum: 1e7 (r5) is too little (arith 17), and the replicate r6 reproduces r2 (25.63 vs
  25.72, arith 28.5 vs 27). RL from the same SFT checkpoint is much less noisy than SFT. **Final RL: 2e7 math, 0 code.**
- But the RL gain depends on the SFT checkpoint: the `runs/experiment.sh` dry run (below) re-does s15 SFT (22.31,
  vs 22.17) and the same RL only gives +1.1 (23.37) instead of +3.5. Two full s15+r2 samples: 25.72 and 23.37.

## Final pipeline dry run (`runs/experiment.sh` with SKIP_PRETRAIN=1 on `d12_baseline`, job 5252659, `results/final/`)

SFT s15 -> RL 2e7 math -> evaluate -> check_flops -> make_submission -> evaluate --submission: runs end to end, no
data warnings. SFT 22.31, RL 23.37, packaged submission 23.87 (same weights; the official solver differs slightly
from our eval call). C_total 1.130e18 = 37.7% of B, so ~62% of B is left for a bigger pretraining.
