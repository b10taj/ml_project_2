# Experiment log

Validation suite (`data/val`, 638 problems), official solver (greedy, 512 tokens). Score = mean of the 4 subsets.
Noise: the same recipe gave 7.02 and 7.35; a subset accuracy has a standard error of up to ~3.5 points (n = 91-200),
the final score ~1 point.

## SFT ablations on the baseline base model (`d12_baseline`, 4x L40S, `runs/sft_sweep.sh`)

Base model: d12, fineweb only, 2520 steps, C_pretrain = 1.022e18 (34.1% of B). Only the SFT mixture changes.

Where things are: this file (curated table + findings); raw results in `results/` (in git, committed from Kuma):
`sweep/<tag>.txt|json|jsonl` (scores, ledger, every generation), `inspect/` (full generations), `logs/` (SLURM logs
with the training loss curves). Jobs: sweep s0-s2 5223287, inspect 5223606, sweep s8-s11 5223760.

**Exploration compute so far** (training FLOPs, for the report): baseline pretraining 1.022e18 + 7 SFT runs
(baseline, s0, s1, s2, s6, s7, s8) 2.471e17 = **1.269e18** (+ s9-s11 when done; smoke test and evaluation negligible).

| Tag | SFT mixture (source:epochs) | Hypothesis | mbpp | py_math | arith | gsm8k | Score | C_SFT (% B) |
|---|---|---|---|---|---|---|---|---|
| baseline | gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1 | reproduce | 0.0 | 23.0 | 1.0 | 4.1 | 7.02 | 1.14 |
| s0_ref | same | noise | 0.0 | 24.5 | 1.5 | 3.4 | 7.35 | 1.14 |
| s1_nochat | gsm8k:4,mbpp:8,tinygsm:1 | does chat help? | 0.0 | 1.0 | 14.0 | 2.7 | 4.43 | 0.28 |
| s2_2x | gsm8k:8,mbpp:16,tinygsm:2,smoltalk:1 | SFT too short? | 0.0 | 27.5 | 2.5 | 4.8 | 8.69 | 1.42 |
| s6_4x | gsm8k:16,mbpp:32,tinygsm:4,smoltalk:1 | even longer? | 2.2 | 14.0 | 2.5 | 5.4 | 6.03 | 1.99 |
| s7_nochat_long | gsm8k:16,mbpp:32,tinygsm:4 | no chat at equal FLOPs (= s0) | 1.1 | 17.0 | 15.5 | 4.1 | 9.42 | 1.14 |
| s8_tgbig | gsm8k:16,mbpp:32,tinygsm_big:0.42 | ~84K unique TinyGSM instead of 21K x4 (= s7 FLOPs) | 1.1 | 39.5 | 13.0 | 4.1 | **14.42** | 1.14 |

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
  Next: unique TinyGSM problems instead of repeats (s8), then + MetaMathQA / Magicoder (s9-s11).
