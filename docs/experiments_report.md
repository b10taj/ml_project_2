# Experiments report (working document for the final report)

Status: Dec 13, 2026. The seed replicates, the full-budget d12 run and the team's final d14 run are now done (sections
6.7 to 6.9). Covers every pretraining experiment: **series A**, SFT-recipe ablations on the baseline base model
(Badis, curated log in [experiments.md](experiments.md)), **series B**, pretraining data-mix ablations (Ilias;
10 mixes plus the fineweb-only control, plus 2 extra seeds of two of them), and **series C**, model size at equal FLOPs
(Ilias; d10, d12, d14, d16 on two mixes at 1.02e18, and d12 at the full budget 2.75e18).
All numbers are on the validation suite (`data/val`, 638 problems) with the official solver (greedy, 512 tokens).
Score = mean of the 4 subset accuracies (= 0.5 math + 0.5 code).

## 0. Headline findings

1. **The pretraining mix has no detectable effect on the score once seed noise is accounted for.** With 3 seeds
   (3 bases x 2 SFTs each) the fineweb-only control scores 20.69 and web_heavy (.6/.2/.2) 21.23: +0.55, 95% CI from
   problem sampling [-0.9, +2.0], and a difference of the three base means of 0.55 with a standard error of 2.3
   (section 6.8). The seed-42 result that motivated the choice (24.81 vs 23.28) was a favourable draw for both
   mixes. Per subset (3-seed means, web_heavy vs control): mbpp_easy 1.1 vs 0.9, python_math 52.8 vs 52.8,
   arithmetic 21.2 vs 20.9, gsm8k_easy 9.8 vs 8.2 (the only visible difference, +1.6).
2. **Base-to-base variation is about 2.5 to 3 points of score** (sd of the three base means: 3.2 for web_heavy, 2.5 for
   the control; sd of 6 runs 3.1 and 2.4), against about 1.2 for the SFT replicates of one base. It is dominated by
   arithmetic, which is almost bimodal: per run, 9 to 23 for 8 of the 12 runs of the two mixes and 30 to 34 for the four
   seed-42 runs. Validation bpb is far less noisy (sd 0.0005 to 0.0013 over seeds), so it is the reliable signal for
   pretraining choices. This is consistent with the earlier gap between our control (24.19 / 22.36) and
   Badis's (19.45 / 17.21; `docs/experiments.md`): two different bases of the same recipe (his control-recipe runs
   gave arithmetic 12 to 19, like our seeds 43 and 44).
3. **Domain data redistributes accuracy rather than adding it** (11 mixes, seed 42): gsm8k_easy, python_math and
   mbpp_easy rose in most mixes, arithmetic fell in all, and none of these differences is larger than the seed
   noise measured in point 2 except possibly gsm8k_easy. The web-share sweep (0.6: 24.8, 0.8: 18.3, 0.9: 22.1, 1.0: 23.3)
   is non-monotone; with seeds 43 and 44 now giving 18.8 and 20.1 for web_heavy, the 18.3 of web80 is within the range
   of one recipe and not an outlier.
4. **Model size at 1.02e18 FLOPs: d12 is optimal by validation bpb**, robust to seed (the d10-to-d12 gap of 0.010 to
   0.012 bpb is 9 to 20 times the seed sd, and the d12-to-d14 gap of 0.003 to 0.004 is 2 to 8 times it). Score
   differences between depths are mostly noise (the d12 advantage in score comes from arithmetic and from the
   seed-42 draw).
5. **Full budget (2.75e18 FLOPs): d14 beats d12 by 0.009 bpb** (0.9459 vs 0.9549 on the same `final_web_heavy`
   validation data, about 18 times the seed sd), as predicted (about 0.010) from the C^0.5 compute-optimal rule fitted on
   the stage-1 curve. The team's final d14 run reached a validation score of 25.54 on the packaged submission
   (C_total 96.9% of B). The d12 full-budget base, with the frozen SFT, scored 19.66, i.e. 2.7x more pretraining compute
   did not raise the downstream score visibly at d12 (3-seed d12 at 1/3 budget: 21.23).
6. **Data volume:** the `_xl` sources held. In the full-budget runs every source stayed at epoch 1 (fineweb_xl,
   finemath_xl, codeparrot_xl = 1/1/1), so codeparrot did not repeat at 3.55B tokens (d12) or 2.41B (d14). Earlier mixes with
   heavy code or math repeated those sources up to 3 times at 1.32B tokens.
7. (Series A, Badis) At a fixed SFT budget, **diverse SFT data beats repetition**, SFT recipe s15 is +15 points over the
   baseline SFT, and math-only RL (2e7 tokens) adds a few points; see [experiments.md](experiments.md).

Corrections to earlier statements in this document and in chat: (a) "web_heavy beats the control at all four depths"
(previous version of this list) rested on single seeds and does not survive the replicates; (b) the 24.81 vs 23.28 gap
and the "unexplained 5-point gap between two controls" are seed-to-seed variation; (c) hypothesis H4/web80 was
described as a pretraining outlier, which the replicates contradict.

## 1. Common protocol

| Item | Value |
|---|---|
| Hardware | SCITAS Kuma, partition `l40s`, 4x NVIDIA L40S (bf16, no Flash Attention 3, SDPA fallback), account `cs-433` |
| Model | d12: 12 layers, width 768, context 1024, 32,768-token fixed tokenizer, `window-pattern=L` |
| Pretraining length | 2,520 steps x 512 sequences x 1,024 tokens = 1.321B tokens (12 tokens per scaling parameter), `C_pretrain = 1.022e18` (34.1% of B) |
| SFT (series B, frozen) | `gsm8k:16,mbpp:32,tinygsm_big:1`, `--device-batch-size=32 --val-every=-1`, warm-started optimizer, same 4 GPUs as pretraining, `C_SFT = 5.64e16` (1.88% of B) |
| Evaluation | `scripts.evaluate`, greedy, 1 sample, 512 new tokens, deterministic. Saved per-problem outputs (`.jsonl`) |
| Seeds | init and global torch seed 42 by default (`nanochat/common.py`); `NANOCHAT_SEED` overrides it for pretraining and SFT of the replicates (seeds 43, 44); data build seed 1337; GPU kernels are non-deterministic, so even equal seeds differ between machines |
| Replication | every base model gets **2 SFT + eval runs** (`SFT_RUNS=2`); we report the mean. d12 web_heavy and the control also have 2 extra seeds (section 6.8) |
| Isolation | only the pretraining mixture (series B) or the depth (series C) changes between runs; steps are set for equal FLOPs, SFT and evaluation are identical |
| Selection data | the validation suite is for evaluation and model selection only, never training |

Statistical caveats used throughout:
- **Sampling error** of one subset (n = 91 to 200) is up to about +/-3.5 points (one problem = 0.5 to 1.1 points).
- **SFT noise**: from series B (11 bases), the sd of one run's score around its base's mean is about 1.2 points; the
  mean of 2 runs has about 0.8. The two runs share the same base.
- **Pretraining (base-to-base) noise, measured on Dec 12 with 3 seeds of d12**: sd of the base means 3.2 (web_heavy) and
  2.5 (control) score points; the seed-42 runs are the highest of each triple. A paired comparison of two single bases
  is only trusted when the difference exceeds about 6 points, or with 3 seeds when it exceeds about 2 standard errors
  (about 4.5 points for two 3-seed means).
- The bootstrap intervals below resample *problems* only, so they are lower bounds on the true uncertainty, and the
  series B and C stage-1 tables are single-seed.
- Pretraining `val_bpb` is measured on each run's own mixture validation split, so it is **not comparable across
  mixes**; it is comparable across depths and seeds of one mixture, where its seed sd is only 0.0005 to 0.0013.

## 2. Compute ledger (exploration, not counted in B)

| Item | Runs | FLOPs | Wall time (4x L40S) |
|---|---|---|---|
| Series A (Badis): baseline pretraining, 18 SFT, 2 control-check SFT, 6 RL, dry run | see `docs/experiments.md` | 2.384e18 (his total) | baseline pretraining 40.6 min + SFT/RL |
| Our own baseline run (`runs/baseline.sh` on `/scratch/itaj`, Dec 5-7): pretraining + SFT | 1 | 1.056e18 | about 40.6 min (log not in the repository) |
| Series B: control re-SFT (d12_baseline), 2 SFT | 2 | 1.13e17 | fill from `sacct` |
| Series B: 10 pretrainings | 10 | 1.022e19 | 405.3 min total = 27.0 GPU-hours |
| Series B: 20 SFT (10 bases x 2) | 20 | 1.128e18 | fill from `sacct` (a few minutes each, evaluation 15 s) |
| Series C stage 1: 6 pretrainings (d10, d14, d16 x 2 mixes) | 6 | 6.135e18 | 244.7 min total = 16.3 GPU-hours |
| Series C stage 1: 12 SFT (6 bases x 2) | 12 | 9.47e17 | fill from `sacct` |
| Seed replicates: 4 pretrainings (d12 x 2 mixes x seeds 43, 44) + 8 SFT | 4 + 8 | 4.09e18 + 4.51e17 | 161.6 min total = 10.8 GPU-hours |
| Series C stage 2: d12 full budget (3.55B tokens) + 2 SFT | 1 + 2 | 2.75e18 + 1.13e17 | 108.8 min = 7.3 GPU-hours |
| **Total exploration (all series)** | | **about 2.94e19** (9.8x B) | **about 68 GPU-h of pretraining (including both baselines) + SFT/RL/eval time** |

Arithmetic check (recomputed from the results files on Dec 13): the pretraining rows are the sums of the logged
`Total training FLOPs estimate` and `Total training time` of the runs; the SFT rows are the number of runs times the
`sft_flops` of the result files (5.64e16 for d12, 3.64e16 d10, 8.3e16 d14, 1.17e17 d16). Badis's total is taken from his
document. The final d14 run (pretraining 2.75e18 + SFT 1.2e17 + RL 3.3e16 = 2.906e18, 96.9% of B, 109 min of
pretraining on 4 GPUs) is the submitted lineage and counts toward B, not toward exploration.

Per-run budget share of a submission built from these models: `C_total = 1.079e18`, 35.96% of B, status OK.
GPU-hours for SFT and Badis's runs: `sacct -u $USER -S 2026-12-07 --format=JobID,JobName,Elapsed,AllocTRES%30`.

## 3. Series A: SFT ablations (owner: Badis, base `d12_baseline`)

Full table, generations and loss curves: [experiments.md](experiments.md), `results/sweep/`, `results/inspect/`. Only
the SFT mixture changes. Scores are single runs unless two values are given.

| ID | Change | Hypothesis | Score | Verdict |
|---|---|---|---|---|
| s0_ref / baseline | `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` | reproduce, measure noise | 7.02 / 7.35 | baseline recipe reproduced; noise about 0.3 here |
| s1_nochat | no smoltalk | chat data helps? | 4.43 | python_math collapses (1.0): too few SFT steps, loops to 512 tokens |
| s2_2x | every source x2 | SFT too short? | 8.69 | slightly better (+1.3), within noise |
| s6_4x | every source x4 | even longer? | 6.03 | repeating TinyGSM hurts python_math (14) |
| s7_nochat_long | no chat at s0's FLOPs | content or steps? | 9.42 | removing smoltalk raises arithmetic 1.5 -> 15.5 (calculator used) |
| s8_tgbig | 84K unique TinyGSM at s7's FLOPs | repetition hurts? | **14.42** | **+22.5 python_math**: diversity beats repetition at fixed budget |
| s9_meta | s8 + MetaMathQA 30K | GSM8K-style reasoning | 13.67 | gsm8k 4.1 -> 11.6 but arithmetic 13 -> 1 (prose style, no calculator) |
| s10_magic | s8 + Magicoder | Python for mbpp | 15.08 | no significant effect, +60% SFT compute |
| s11_all | s8 + both | both | 12.02 | MetaMathQA penalty dominates |
| s12_tg2x | 168K unique TinyGSM | diversity keeps paying | 17.87 / 19.53 | +4 over s8, for +0.6% of B |
| s13_tgfull | 200K TinyGSM | saturation | 19.45 / 17.21 | same as s12 within noise |
| s14_meta_small | s8 + MetaMathQA 5K | small dose | 14.14 / 12.64 | lowers arithmetic, no gsm8k gain: MetaMathQA dropped |
| s15_tgxl_half | `gsm8k:16,mbpp:32,tinygsm_xl:0.5` (340K TinyGSM) | where does it saturate? | 22.17 | **best SFT recipe**: +2.7 over s13 on the same base; used in the final run |
| s16_tgxl_full | `gsm8k:16,mbpp:32,tinygsm_xl:1` (679K TinyGSM) | still paying? | 22.14 | saturated: 2x the SFT compute (5.0% of B) buys nothing |

Decision carried into series B: SFT = s13 (`gsm8k:16,mbpp:32,tinygsm_big:1`), frozen for all mix, size and replicate
runs. It was later superseded by s15 for the final run (+2.7 on Badis's base), so the pretraining ablations used an SFT
recipe that is weaker than the final one; we assume the relative comparisons transfer (untested). The gap between its two
measured scores (19.45 and 17.21, Badis's base) and the series B control (24.19 and 22.36, our base) is resolved in 6.8:
the same recipe on two different bases.

## 4. Series B: pretraining data-mix ablations (owner: Ilias)

### 4.1 Design

- **Question.** Which mix of fineweb (general web), finemath (FineMath-4+) and codeparrot (clean Python) in the 1.32B
  pretraining tokens maximizes the downstream math+code score, with everything else fixed?
- **Hypotheses (declared before running).**
  - H1: math pages raise gsm8k_easy and arithmetic.
  - H2: code raises python_math and mbpp_easy.
  - H3: pure domain data without web text (no_web) loses general language ability and hurts after SFT.
  - H4 (added after the first 8 runs): a small domain dose on top of mostly web text (0.8/0.1/0.1, 0.9/0.05/0.05)
    keeps the control's arithmetic and still gains on gsm8k/python_math/mbpp, i.e. the score is monotone in web share.
- **Artifacts.** Mixtures `configs/mixtures/abl_*.json`; runner `runs/abl/abl_mix.sh`, submission
  `runs/abl/submit.sh`, summary `runs/abl/summary.sh`; results `results/abl/<tag>_pretrain.log`,
  `results/abl/<tag>_sft{1,2}.{txt,json,jsonl}`.   Jobs 5237557 to 5237564 (first 8 mixes; control and web80/web90 job IDs: fill). Commits `9cebd27`,
    `e5b907c`, `4d1ffec`, `2847c98`, `75b4879`, `a915056`.
- **Reproduce one run:** `MIX=abl_web_heavy sbatch --job-name=abl_web_heavy --gpus=4 --cpus-per-task=32 --time=01:30:00 runs/slurm_kuma.sh runs/abl/abl_mix.sh`;
  control: `bash runs/abl/submit.sh --control`. Needs the sources of `configs/data/team_v1.json` built first.

### 4.2 Results

Weights are token proportions fineweb / finemath / codeparrot. Subset columns are the mean of 2 SFT runs.

| Exp | Tag | Mix | Run 1 | Run 2 | **Score** | mbpp | py_math | arith | gsm8k | math fam | code fam |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 control | d12_baseline | 1 / 0 / 0 | 24.19 | 22.36 | **23.28** | 0.55 | 52.25 | 33.50 | 6.80 | 20.15 | 26.40 |
| B1 | d12_web_heavy | .6 / .2 / .2 | 23.42 | 26.20 | **24.81** | 0.55 | 58.00 | 31.50 | 9.18 | 20.34 | 29.27 |
| B2 | d12_no_web | 0 / .5 / .5 | 23.31 | 22.51 | 22.91 | 3.85 | 57.75 | 19.50 | 10.54 | 15.02 | 30.80 |
| B3 | d12_code_heavy | .2 / .2 / .6 | 21.25 | 23.23 | 22.24 | 1.65 | 55.75 | 16.25 | 15.31 | 15.78 | 28.70 |
| B4 | d12_math_heavy | .2 / .6 / .2 | 22.70 | 20.41 | 21.55 | 4.95 | 57.50 | 10.50 | 13.27 | 11.88 | 31.22 |
| B5 | d12_mental | .3 / .4 / .3 | 22.09 | 20.96 | 21.52 | 4.40 | 52.75 | 18.75 | 10.20 | 14.48 | 28.57 |
| B6 | d12_fm30 | .7 / .3 / 0 | 20.24 | 20.96 | 20.60 | 1.65 | 51.50 | 17.00 | 12.24 | 14.62 | 26.57 |
| B7 | d12_balanced | .4 / .3 / .3 | 20.50 | 19.50 | 20.00 | 0.55 | 51.50 | 18.75 | 9.18 | 13.97 | 26.02 |
| B8 | d12_cp30 | .7 / 0 / .3 | 20.61 | 18.35 | 19.48 | 1.10 | 56.25 | 12.75 | 7.82 | 10.29 | 28.67 |
| B9 | d12_web90 | .9 / .05 / .05 | 22.29 | 21.94 | 22.12 | 0.55 | 50.25 | 29.50 | 8.16 | 18.83 | 25.40 |
| B10 | d12_web80 | .8 / .1 / .1 | 18.84 | 17.76 | **18.30** | 1.65 | 50.75 | 14.00 | 6.80 | 10.40 | 26.20 |

Difference to the control (percentage points, mean of 2 runs). The CI is a paired bootstrap over problems (2,000
resamples), so it ignores training noise.

| Exp | Score | 95% CI (sampling only) | mbpp | py_math | arith | gsm8k |
|---|---|---|---|---|---|---|
| B1 web_heavy | +1.53 | [-0.80, +3.98] | 0.0 | +5.75 | -2.0 | +2.4 |
| B2 no_web | -0.37 | [-3.03, +2.30] | +3.3 | +5.5 | -14.0 | +3.7 |
| B3 code_heavy | -1.04 | [-3.68, +1.60] | +1.1 | +3.5 | -17.3 | +8.5 |
| B4 math_heavy | -1.72 | [-4.09, +0.83] | +4.4 | +5.25 | -23.0 | +6.5 |
| B5 mental | -1.75 | [-4.08, +0.76] | +3.9 | +0.5 | -14.8 | +3.4 |
| B6 fm30 | -2.68 | [-5.18, +0.01] | +1.1 | -0.75 | -16.5 | +5.4 |
| B7 balanced | -3.28 | [-5.68, -0.83] | 0.0 | -0.75 | -14.8 | +2.4 |
| B8 cp30 | -3.80 | [-5.99, -1.51] | +0.6 | +4.0 | -20.8 | +1.0 |
| B9 web90 | -1.16 | [-3.67, +1.29] | 0.0 | -2.0 | -4.0 | +1.4 |
| B10 web80 | -4.98 | [-7.55, -2.56] | +1.1 | -1.5 | -19.5 | 0.0 |

Pretraining facts (all runs: 2,520 steps, 1,321,205,760 tokens, 1.022e18 FLOPs, 2.7 GPU-hours, MFU about 29%).
Tokens per source are mixture weight x 1.32B; "epochs" is the per-source counter at the last step (>1 means repetition).

| Exp | Tokens fw / fm / cp (M) | Epochs fw / fm / cp | Final train loss | Min val bpb (own mix) | Wall (min) |
|---|---|---|---|---|---|
| B0 | 1321 / - / - | 1 / - / - | 3.176 | 1.0065 | 40.6 |
| B1 | 793 / 264 / 264 | 1 / 1 / 1 | 2.812 | 0.9954 | 40.4 |
| B2 | - / 661 / 661 | - / **2** / **3** | 1.256 | 0.6657 | 40.8 |
| B3 | 264 / 264 / 793 | 1 / 1 / **3** | 2.135 | 0.9050 | 40.4 |
| B4 | 264 / 793 / 264 | 1 / **2** / 1 | 2.119 | 0.8672 | 40.8 |
| B5 | 396 / 529 / 396 | 1 / 1 / 1 | 2.002 | 0.9330 | 40.8 |
| B6 | 925 / 396 / - | 1 / 1 / - | 2.902 | 0.9918 | 40.5 |
| B7 | 529 / 396 / 396 | 1 / 1 / 1 | 2.563 | 0.9658 | 40.3 |
| B8 | 925 / - / 396 | 1 / - / 1 | 3.008 | 1.0037 | 40.6 |
| B9 | 1189 / 66 / 66 | 1 / 1 / 1 | 3.135 | 1.0084 | 40.2 |
| B10 | 1057 / 132 / 132 | 1 / 1 / 1 | 3.160 | 1.0055 | 40.5 |

Per-experiment conclusions:

- **B0 control (fineweb only).** Reference. mbpp_easy is 0.55 (a single problem, id 310), python_math 52, arithmetic
  33.5 (answers like `#### 30` with no visible reasoning), gsm8k_easy 6.8. Its SFT runs differ by 1.8 points.
  *Open issue*: Badis's s13 runs on the same base and recipe gave 19.45 and 17.21. Pooling all four control runs gives
  mean 20.8 and sd 3.1, so the true SFT-to-SFT noise on this base is about 3 points, larger than the 1.3 estimated from
  series B. Possible causes to check: differences between `runs/sft_sweep.sh` and `runs/abl/abl_mix.sh`, the data
  built at the time, or just chaotic SFT. Until resolved, treat any difference under about 3 points as unproven.
- **B1 web_heavy (.6/.2/.2).** Best score (24.81, +1.5), driven by python_math (+5.75), gsm8k_easy (+2.4) and the only
  mix that keeps arithmetic (31.5 against 33.5). mbpp_easy stays at 0.55. Not significant on its own. It is the only
  mix that does not trade arithmetic for the harder subsets, which makes it the main candidate to replicate. Two runs
  differ by 2.8 points.
- **B2 no_web (0/.5/.5).** Falsifies H3 as stated: removing web text does not hurt python_math (57.75) or gsm8k_easy
  (+3.7), and gives mbpp_easy 3.85 (4 distinct problems solved, against 1 for the control). Costs 14 points of
  arithmetic. Caveat: it repeats finemath twice and codeparrot three times, and its val bpb (0.666) mostly reflects
  easy-to-predict text. Its robustness at the final token count is unknown.
- **B3 code_heavy (.2/.2/.6).** Best gsm8k_easy of all (15.3, +8.5), contradicting H1 (math pages should win). A
  plausible explanation, not tested: the SFT solutions are Python programs, so code pretraining transfers to
  math-by-program. mbpp_easy only 1.65, so code alone does not fix mbpp. Repeats codeparrot 3x.
- **B4 math_heavy (.2/.6/.2).** Highest mbpp_easy (4.95, 8 distinct problems solved) and python_math 57.5, but the worst
  arithmetic (10.5, -23). gsm8k_easy +6.5 supports H1 for word problems only.
- **B5 mental (.3/.4/.3).** mbpp_easy 4.4, python_math unchanged (+0.5), arithmetic -14.8. Neither better nor worse than
  its neighbours. The file `abl_mental.json` still carries the copied example comment (rename or fix before the final
  config).
- **B6 fm30 (.7/.3/0), single factor math.** Math pages alone: gsm8k_easy +5.4, python_math -0.75, mbpp +1.1,
  arithmetic -16.5. Partially supports H1 (word problems, not arithmetic).
- **B7 balanced (.4/.3/.3).** No gain on any subset except gsm8k_easy +2.4; arithmetic -14.8. Significantly below the
  control (CI excludes 0, though only for sampling noise).
- **B8 cp30 (.7/0/.3), single factor code.** Code alone: python_math +4.0, mbpp +0.6, gsm8k_easy +1.0, arithmetic
  -20.8. Supports H2 only for python_math and is the worst score. Two runs differ by 2.3.
- **B9 web90 (.9/.05/.05).** 22.12 (-1.2, CI [-3.7, +1.3]), statistically tied with the control. Almost the control's
  profile: arithmetic 29.5 (-4.0), python_math 50.25 (-2.0), gsm8k_easy 8.2 (+1.4), mbpp 0.55 (the same single problem
  as the control). A 5% dose of math and code is too small to move any subset beyond noise. Its two SFT runs agree
  (22.29 / 21.94). Arithmetic outputs hit the token limit more often (16.8% vs 12.2%).
- **B10 web80 (.8/.1/.1).** The worst score of all (18.30, -5.0, CI [-7.6, -2.6]), with no gain anywhere: gsm8k_easy
  6.8 (= control), python_math 50.75, mbpp 1.65 (3 problems), and arithmetic 14.0 (-19.5). Pooled by type, arithmetic
  is low on every operation (2-digit addition 12% vs 42% for the control). Training was normal (final loss 3.160, 40.5
  min), and both SFT runs agree (18.84 / 17.76), so this is a property of this *base model*, not SFT noise. Since its
  mix lies between web90 (22.1) and web_heavy (24.8), which both do well, **H4 is rejected as a mix effect and the dip
  is most plausibly pretraining-seed variance** (different data order and kernel non-determinism give a different
  base). Direct test: rerun pretraining of web80 (section 5).

### 4.3 Cross-experiment analysis

- **Web-share sweep.** Score by web share: 0.2 (code_heavy, math_heavy) 21.6-22.2; 0.4 (balanced) 20.0; 0.6
  (web_heavy) **24.8**; 0.8 (web80) **18.3**; 0.9 (web90) 22.1; 1.0 (control) 23.3. There is no trend: the sd across
  these points (about 2.1) is about 2.5x the SFT noise of a mean of 2 runs, and the two extremes of the range (0.6
  and 0.8) are adjacent mixes. Conclusion: at this scale the mix effect on
  the score is smaller than the base-to-base variation; do not claim a ranking among mixes.
- **Where the gains are.** gsm8k_easy rises with domain data in 9 of 10 mixes (+1.0 to +8.5; no change for web80),
  and python_math in 5 of 10 (+3.5 to +5.75; all of them with at least 0.2 code or finemath).
  mbpp_easy rises to 3.9 to 5.0 (4 to 8 distinct problems of 91 solved across the two runs) only with mixes that
  have at least 0.4 finemath together with codeparrot (B2, B4, B5). Single-factor mixes (B6, B8), B7 and the
  low-dose mixes (B9, B10) do not.
- **Where the losses are.** Arithmetic falls by 2 (B1) to 23 points (B4) in every mix. The saved outputs are bare
  `#### <number>` answers with 100% `####` usage and no visible calculator tokens (special tokens are stripped, so
  tool use cannot be counted from the files). Per-type breakdown (pooled over both SFTs): the control is strongest on
  2-digit addition and multiplication (42 and 44%) and web_heavy keeps addition (47%) but loses multiplication (26%);
  math_heavy is below 15% on every type except 2-digit subtraction. This looks like a "direct-answer" skill that
  web text keeps and math/code pages displace, but the trend is not monotone in the web share (fm30 and cp30, both 0.7
  web, score 17 and 12.8), so it is more likely driven by SFT/pretraining run noise than by the mix. It needs the
  pretraining replicate (5.1) to decide.
- **H1 (math pages -> gsm8k and arithmetic):** gsm8k yes (fm30 +5.4, math_heavy +6.5), arithmetic no (negative).
  **H2 (code -> python_math and mbpp):** python_math partly (cp30 +4.0), mbpp no. **H3:** rejected (B2).
- **Truncation.** Arithmetic outputs hit the 512-token limit in 4 to 17% of problems (control 12.2%, web_heavy 12.0%,
  web90 16.8%, web80 9.0%, mental 4.2%), i.e. loops; truncation is not what separates the mixes (web80 has the
  fewest of the low-arithmetic mixes yet the lowest arithmetic).
- **Family summary.** Only web_heavy matches the control's math family (20.34 vs 20.15) while also gaining on code
  (29.3 vs 26.4); the best code families are math_heavy (31.2) and no_web (30.8) but at a large math cost. Choosing
  between web_heavy and fineweb-only needs the replicate of section 5.

### 4.4 Threats to validity

- Pretraining noise was unmeasured when series B and C stage 1 were run; the replicates (6.8) later gave a
  base-to-base sd of 2.5 to 3.2 points. All series B and stage-1 scores are single-seed (our seed-42 draw, a high one
  for the two replicated configurations, see 6.8), so their ranking is not reliable; their bpb values are.
- Control discrepancy (4.2): explained by base-to-base variation (6.8), not by SFT noise (about 1.2).
- Arithmetic (25% of the score) is dominated by whether the model stops after a short answer, a behavior that varies a
  lot between runs, so it can swamp the mix signal in the score. Subset-level evidence (gsm8k_easy, python_math) is
  more informative for the mix question than the aggregate.
- Selection on the 638-problem validation suite (4 subsets, 91 to 200 problems each) risks picking a lucky mix; the
  hidden test has the same subsets.
- Repetition (epochs >1 in B2, B3, B4) confounds "mix" with "repeated data".
- Fixed 1.32B-token d12: the ranking may change at the final scale (more tokens, possibly another depth).
- Source token counts for the series B sources come from epoch counters only; the built sources' manifests are summarised in `results/data_report.txt` (Dec 10).

## 5. Next experiments (before the Dec 12 hand-off and the Dec 14 freeze)

| Prio | Experiment | Why | Cost |
|---|---|---|---|
| 1 | ~~Re-run pretraining (seeds 43, 44) of the control and web_heavy~~ **done Dec 12** (section 6.8) | measured pretraining noise (sd 2.5 to 3.2 points) | 4 x 40 min on 4 GPUs |
| 2 | ~~Re-run SFT of the control~~ explained: the control gap is base-to-base variation (section 6.8) | | |
| 3 | ~~Fineweb-dominant mixes .8/.1/.1 and .9/.05/.05~~ done (B9, B10): no trend | | |
| 4 | Per-source held-out bpb of all bases on fixed fineweb, finemath and codeparrot validation files | a comparable pretraining signal across mixes | not done (no GPU time) |
| 5 | ~~Repetition check at the final budget~~ done: all `_xl` sources at epoch 1 (section 6.7) | | |
| 6 | Free fineweb filter (`language_score`) | optional lever | not done |
| 7 | ~~Model size sweep~~ stage 1 (section 6.4) and full-budget d12 (section 6.7) done; d14 at the full budget is the team's final run | choose depth | done |

Original hand-off note (Dec 10, superseded by section 7): the evidence did not separate the mixes, and the replicates
confirmed that.

## 6. Series C: model size versus training length (owner: Ilias; stage 1 and the full-budget d12 run done, d14 is the final run)

### 6.1 Design

Model size becomes the second varied parameter. Everything else stays as in series B: the same frozen SFT, evaluation,
seed 42 and batch size (512 sequences, which `base_train`'s auto rule gives for d10 to d16), with the learning rates
and weight decay left to nanochat's depth scaling. At a fixed pretraining budget, a deeper model sees fewer tokens, so
"size" and "tokens per parameter" move together (iso-FLOP). F = 6N + 12 n d T, N = 12 n d^2 + V d.

| Depth | Width | N (M) | F (FLOPs/token) | Stage 1 steps / tokens / tok per param | Stage 2 steps / tokens / tok per param |
|---|---|---|---|---|---|
| d10 | 640 | 70 | 4.99e8 | 3905 / 2.05B / 29 | not planned (data) |
| d12 | 768 | 110 | 7.74e8 | 2520 / 1.32B / 12 (exists) | 6778 / 3.55B / 32 |
| d14 | 896 | 164 | 1.14e9 | 1711 / 0.90B / 5.5 | 4603 / 2.41B / 14.7 |
| d16 | 1024 | 235 | 1.61e9 | 1211 / 0.64B / 2.7 | 3257 / 1.71B / 7.3 |

- **Stage 1 (proxy, C_pretrain = 1.022e18, 34.1% of B):** the same FLOPs as all series B runs, about 41 min each on 4 L40S.
  Mixes: the fineweb-only control (clean, no repetition) and `abl_web_heavy` (best nominal mix, tied with the control).
  New runs: d10, d14, d16 for each mix = 6 runs; the d12 points already exist (`d12_baseline`, `d12_web_heavy`).
- **Stage 2 (full budget, C_pretrain = 2.75e18, 91.7% of B):** the budget of the final run, leaving 8.3% for SFT
  (1.9% at d12, 3.9% at d16) and a possible RL stage. Depths d12, d14, d16 on the mix chosen after stage 1. About 109 min each.
  The steps are from the formula and must be verified against `C_pretrain` of the first ledger.
- **Why not d8 or d18 and d20?** d8 would need 9.7B tokens (230 tokens per parameter), far beyond the data we have
  built; d18 and d20 would get 3.9 and 2.1 tokens per parameter at the full budget, which is far from the 12 tokens per
  parameter nanochat was tuned for.
- **Commands:** `bash runs/abl/submit_size.sh proxy` (both mixes), `bash runs/abl/submit_size.sh full abl_web_heavy`
  (`--dry-run` prints the sbatch lines). `runs/abl/abl_mix.sh` now takes `DEPTH` and `DBS`; tags are `d<depth>_<mix>`
  and `d<depth>_<mix>_full`. Each job also runs the 2 SFT + evaluations and writes `results/abl/<tag>_sft{1,2}.*`.

### 6.2 Hypotheses (declared before running)

- **H5, iso-FLOP optimum at 1.02e18.** The best depth by validation bpb at 1.02e18 is d10 or d12 (12 tokens per
  parameter at d12 is nanochat's measured optimum), and d16 (2.7 tokens per parameter) is clearly worst.
- **H6, the optimum moves up with budget.** For compute-optimal training the best parameter count grows roughly as
  C^0.5 (Hoffmann et al. 2022), so the optimum at 2.75e18 (2.7x more compute) has about 1.6x more parameters than at
  1.02e18, i.e. d14 if the proxy optimum is d12. Prediction: at the full budget d14 >= d12 > d16 in bpb and score.
- **H7, capacity-limited subsets benefit from size.** gsm8k_easy and mbpp_easy are capacity-limited (mbpp is about 1% at
  d12), whereas arithmetic and python_math depend mostly on SFT format, so larger models should raise the former more
  than the latter, if they see enough tokens.
- **H8, exploratory: mix and size interact.** Domain mixes repeat finemath and codeparrot when the token count is
  large; a bigger model needs fewer tokens, so web_heavy's gains over the control (python_math +5.75, gsm8k +2.4 at d12)
  should not shrink with depth. Weak prior; the noise level can hide it.

### 6.3 Decision rules and how to read the results

- **Primary signal: validation bpb.** For one mixture, val bpb is measured on the same data at every depth, so unlike
  across mixes it is comparable across depths, and it is much less noisy than the score. Use the isoFLOP curve of
  `Minimum validation bpb` for each mix (from `results/abl/<tag>_pretrain.log`) to locate the optimum.
- **Secondary: score and subsets**, mean of 2 SFTs, with the series B noise (sd about 1.2 per SFT run, base-to-base
  variation of 3 to 5 points seen for web80). Prefer the depth that is best in bpb unless the score differs by more than
  about 4 points the other way.
- **SFT cost differs with size** (C_SFT is 1.9% of B at d12, 3.9% at d16 for the same SFT tokens): compare depths on
  `C_pretrain` for the isoFLOP curve, and report C_total as well.
- **Weight decay.** `base_train` scales weight decay with depth (0.440, 0.280, 0.188, 0.131 for d10 to d16, from the
  logs), so size is not varied with weight decay held fixed; depth and weight decay move together as nanochat
  intends. It scales with the compute-optimal horizon (12 tokens per parameter), not with the steps actually run, so
  the overtrained d12 at 3.55B tokens in stage 2 will use the d12 value unchanged. That is a possible hidden confound
  there. If time remains, try `--weight-decay` and `--warmdown-ratio` at the chosen depth.
- **Data volume (stage 2).** d12 at 3.55B tokens needs about 5.3B document tokens after cropping. Check
  `train_chars` in `$NANOCHAT_BASE_DIR/data/{fineweb,finemath,codeparrot}/manifest.json` (about 4 characters per token)
  against 0.8x, 0.2x and 0.2x of that for web_heavy, or the epoch counters in the logs will show the repetition.

### 6.4 Results, stage 1 (C_pretrain = 1.022e18, all runs finished)

Facts checked against the logs: every run used 512 sequences per step (no batch-size surprise), the ledger matches the
plan (`C_pretrain` 1.0224e18 for d10 and d12, 1.0222e18 for d14, 1.0226e18 for d16), and no run ran out of memory at
the default micro-batch of 32 (peak 11.7, 16.0, 21.3 and 27.3 GB for d10 to d16 on 48 GB GPUs). Score and subsets are
the mean of 2 SFTs; "diff" is the gap between the 2 runs.

| Tag | Depth | Mix | Steps | Tokens / param | Min val bpb | Run 1 | Run 2 | **Score** | mbpp | py_math | arith | gsm8k | C_total (% B) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d10_baseline | 10 | 1/0/0 | 3905 | 29 | 1.0182 | 19.71 | 18.59 | 19.15 | 0.55 | 50.50 | 18.75 | 6.80 | 35.3 |
| d12_baseline | 12 | 1/0/0 | 2520 | 12 | **1.0065** | 24.19 | 22.36 | **23.28** | 0.55 | 52.25 | 33.50 | 6.80 | 36.0 |
| d14_baseline | 14 | 1/0/0 | 1711 | 5.5 | 1.0091 | 21.10 | 20.00 | 20.55 | 1.10 | 54.75 | 17.50 | 8.84 | 36.8 |
| d16_baseline | 16 | 1/0/0 | 1211 | 2.7 | 1.0171 | 16.47 | 18.42 | 17.44 | 0.55 | 41.75 | 16.25 | 11.22 | 38.0 |
| d10_web_heavy | 10 | .6/.2/.2 | 3905 | 29 | 1.0056 | 22.48 | 25.33 | 23.90 | 1.65 | 55.25 | 28.50 | 10.20 | 35.3 |
| d12_web_heavy | 12 | .6/.2/.2 | 2520 | 12 | **0.9954** | 23.42 | 26.20 | **24.81** | 0.55 | 58.00 | 31.50 | 9.18 | 36.0 |
| d14_web_heavy | 14 | .6/.2/.2 | 1711 | 5.5 | 0.9996 | 20.85 | 20.99 | 20.92 | 3.30 | 55.50 | 14.00 | 10.88 | 36.8 |
| d16_web_heavy | 16 | .6/.2/.2 | 1211 | 2.7 | 1.0113 | 21.60 | 20.22 | 20.91 | 2.20 | 60.50 | 11.75 | 9.18 | 38.0 |

Training facts: wall time 45.2, 40.6, 40.2 and 37.0 min for d10 to d16 (MFU 26%, 29%, 29%, 31.5%: larger models use the
GPUs better), 4 GPUs each. `base_train` scaled weight decay automatically with depth: 0.440 (d10), 0.280 (d12), 0.188
(d14), 0.131 (d16); no learning-rate scaling since the batch is always 512 sequences.

Differences to d12 with the same mix (mean of 2 SFTs, 95% CI from resampling problems only):

| Mix | d10 | d14 | d16 |
|---|---|---|---|
| fineweb only | -4.12 [-6.65, -1.73] | -2.73 [-5.06, -0.31] | -5.83 [-8.54, -3.17] |
| web_heavy | -0.91 [-3.22, +1.46] | -3.89 [-6.40, -1.39] | -3.90 [-6.23, -1.45] |

Score without arithmetic (mean of the other 3 subsets), which removes the noisiest subset:

| Mix | d10 | d12 | d14 | d16 |
|---|---|---|---|---|
| fineweb only | 19.28 | 19.87 | 21.56 | 17.84 |
| web_heavy | 22.37 | 22.58 | 23.23 | 23.96 |

web_heavy minus the control at the same depth (score, 95% CI sampling only; then per subset):

| Depth | Score | mbpp | py_math | arith | gsm8k |
|---|---|---|---|---|---|
| d10 | +4.75 [+2.55, +7.06] | +1.1 | +4.8 | +9.8 | +3.4 |
| d12 | +1.53 [-0.83, +3.94] | 0.0 | +5.8 | -2.0 | +2.4 |
| d14 | +0.37 [-2.02, +2.77] | +2.2 | +0.8 | -3.5 | +2.0 |
| d16 | +3.46 [+0.96, +5.99] | +1.6 | +18.8 | -4.5 | -2.0 |

### 6.5 Findings

- **H5 supported: d12 is the iso-FLOP optimum at 1.02e18.** The bpb curve is U-shaped for both mixes with its minimum at
  d12 among the four depths; a parabola fitted in log N puts the optimum at d12.8 (control, 129M parameters) and d12.4
  (web_heavy, 119M). The score agrees: d12 is best for both mixes (23.28 and 24.81), and every other depth is
  significantly lower for the control and for web_heavy at d14 and d16 (sampling-only CIs). Two qualifications: the
  curve is flat (0.012 bpb between the best and worst depth), and bpb "d16 clearly worst" holds only for web_heavy: for
  the control d10 (1.0182) and d16 (1.0171) are equal.
- **The d12 score advantage is mostly arithmetic.** Arithmetic is 33.5 and 31.5 at d12 (control, web_heavy) against
  11.8 to 18.8 at d14 and d16, and 18.8 and 28.5 at d10. Without arithmetic the ranking changes: web_heavy has
  22.4, 22.6, 23.2 and 24.0 at d10 to d16, a flat to slightly rising trend, and the control peaks at d14 (21.6). Since
  arithmetic is the subset most sensitive to the SFT/pretraining draw (series B, web80), the bpb curve is the more
  reliable evidence, and the score says "d12 is not worse than the others", not "d12 is much better".
- **Control d10 is confounded by repetition.** Its log ends with `epoch: fineweb=2`: 4 fineweb shards run out before
  2.05B tokens. Its 4-point score deficit therefore mixes size and repeated data. web_heavy at d10 does not repeat
  (fineweb 1.23B tokens, epoch 1) and loses only 0.9 against d12 (not significant).
- **H7 weakly supported at most.** For the control, gsm8k_easy rises with depth (6.8, 6.8, 8.8, 11.2 for d10 to d16;
  d16 vs d12 is +4.4 points, about 6 problems of 147, roughly 1.5 standard errors) and mbpp_easy stays at 0.55 to 1.1.
  For web_heavy gsm8k_easy is flat (10.2, 9.2, 10.9, 9.2). mbpp_easy is highest for web_heavy at d14 (3.30, five distinct
  problems solved) but that is 3 problems of 91. Arithmetic and python_math move more than the capacity-limited subsets
  (the d16 control python_math drops to 41.75, which looks like a bad base, as web80 did). Treat H7 as not demonstrated.
- **H8 (mix and size): not supported after replication.** At seed 42, web_heavy was ahead of the control at every depth
  (+4.75, +1.53, +0.37, +3.46), driven by python_math (+0.8 to +18.8) and gsm8k_easy, with lower arithmetic from d12 to d16.
  But the d12 pair is the one replicated, and its 3-seed difference is +0.55 (6.8); the other depths are single seed
  and share seed and SFT, and some control bases were weak (d10 repetition, d16 python_math collapse), so the
  four differences are neither independent nor evidence of a mix effect.
- **H6 (optimum moves to d14 at 2.75e18) is supported by the loss**: at the full budget d14 beats d12 by 0.009 bpb
  (6.7), matching the predicted 0.010 from the stage-1 curve. Its downstream benefit is not separately established.
- **Cost of size.** A bigger model also costs more SFT (C_SFT 1.9% of B at d12, 3.9% at d16) and fewer tokens, with no
  compensating gain at this budget, so d16 is dominated at 1.02e18.

### 6.6 Implications for stage 2 and the hand-off

1. **Data volume (resolved by building larger sources, Dec 10).** The control at d10 already repeated fineweb (2 epochs
   at 2.05B tokens, 4 shards), so the full-budget runs use new sources in `configs/data/team_v2.json` and the mixture
   `configs/mixtures/final_web_heavy.json` (fineweb_xl 8 shards, finemath_xl 16 shards, codeparrot_xl all 10 files).
   The plain `fineweb` entry (4 shards) is unchanged because the fixed tokenizer is trained on it. Built sizes
   (`results/data_report.txt`, tokens = train characters / 4.3):

   | Source | Train docs | ~Tokens | Duplicates | Contaminated |
   |---|---|---|---|---|
   | fineweb_xl | 8,344,449 | 5.95B | 16,565 | 0 |
   | finemath_xl | 1,672,864 | 1.95B | 0 | 16 |
   | codeparrot_xl | 470,278 | 1.13B | 4,750 | 0 |

   `data_report.sh` flags fineweb_xl and finemath_xl as OK and codeparrot_xl as TIGHT at 3.55B tokens (needs 1.09B
   under a 35% crop assumption). That assumption is pessimistic: calibrating on the series B epoch counters (old
   fineweb/finemath/codeparrot builds repeated at about 1.3-2.05B, 0.53-0.79B and 0.33-0.40B target tokens) gives about
   0.8-1.0B usable code tokens against 0.71B needed, so codeparrot_xl should stay near one epoch. The calibration is
   approximate (the two codeparrot bounds are not fully consistent), so the `epoch:` counters of the stage-2 logs are
   the final word, and they confirmed it: all three sources stayed at epoch 1 (6.7). Series B showed 3 epochs of code
   did not hurt (`no_web` 22.9, `code_heavy` 22.2; single seed), and data-constrained scaling results (Muennighoff et
   al. 2023) report little loss for a few epochs.
2. **Which depth for the final run?** (written before stage 2) The stage-1 evidence supported d12 at 1/3 budget; the C^0.5
   rule predicted d14 at 2.75e18; stage 2 confirmed d14 by loss (6.7).
3. **Reduced stage 2.** Planned: d12 and d14 at the full budget; d16 dropped as dominated at stage 1. Executed as the
   d12 run (6.7) and the team's d14 final run.
4. **Replicates (done, Dec 12; see 6.8).** Four seed replicates (d12 web_heavy and the control, seeds 43 and 44,
   `runs/abl/submit_replicates.sh`, tags `d12_<mix>_s43`, `_s44`) were run. They show that the +1.5 at seed 42 was a
   favourable draw: the 3-seed difference is +0.55 with a standard error of 2.3.

### 6.7 Stage 2 (full budget, 2.75e18 FLOPs): d12 run here, d14 is the team's final run

Mixture `final_web_heavy` (fineweb_xl .6, finemath_xl .2, codeparrot_xl .2), data `configs/data/team_v2.json`.
Both bases use the same validation split (the `_xl` sources), so their bpb is comparable. Weight decay was scaled
automatically (0.280 at d12, 0.188 at d14), batch 512 sequences, no out-of-memory.

| Tag | Depth | Steps | Tokens (tokens per param) | C_pretrain | Epochs fw / fm / cp | Min val bpb | Wall | SFT | Score |
|---|---|---|---|---|---|---|---|---|---|
| d12_final_web_heavy_full | 12 | 6778 | 3.55B (32) | 2.750e18 | 1 / 1 / 1 | 0.9549 | 108.8 min | frozen (`gsm8k:16,mbpp:32,tinygsm_big:1`), 2 runs | 20.06, 19.27 (mean 19.66) |
| d14_final (Badis, `results/final/`) | 14 | 4603 | 2.41B (14.7) | 2.750e18 | 1 / 1 / 1 | **0.9459** | 109.1 min | s15 (`gsm8k:16,mbpp:32,tinygsm_xl:0.5`) then RL 2e7 math | SFT 25.82, RL 25.07, packaged submission 25.54 |

- **d14 beats d12 on bpb by 0.0090** (0.9459 vs 0.9549), as predicted from the stage-1 curve (extrapolated 0.010 at 1.6x
  the optimum parameter count); the seed sd of bpb is 0.0005 to 0.0013, so this is robust. H6 is supported for the
  loss. It is not tested downstream: the two bases were evaluated with different SFT recipes (the d12 run with the
  frozen series B recipe, d14 with Badis's final one), so 19.66 and 25.82 must not be compared directly.
- **Comparable downstream evidence for the d14 base** (same SFT s15, same RL; both from Badis, `results/final/`): the
  d12 dry run on the fineweb-only 1/3-budget base scored 22.31 (SFT) and 23.37 (RL), the d14 final base scored 25.82
  and 25.07. The SFT-stage difference is +3.51 (paired bootstrap over problems [+0.23, +6.86]) and the RL-stage
  difference +1.70 ([-1.95, +5.15]); with a base-to-base sd of 2.5 to 3, this is suggestive but not significant. The
  gains are in arithmetic (12.5 to 19.0 at SFT) and gsm8k_easy (9.5 to 15.0).
- **The d12 full-budget base shows no downstream gain over d12 at 1/3 budget with the frozen SFT** (19.66, against 21.23
  for the 3-seed web_heavy mean at 1.02e18): bpb improves with 2.7x more tokens, the score does not move beyond noise
  (gsm8k_easy 13.6 vs 9.8, python_math 47.0 vs 52.8, arithmetic 17.5 vs 21.2, mbpp_easy 0.55 vs 1.1).
- **Data volume held.** All three `_xl` sources stayed at epoch 1 in both runs.
- **Evaluation is not exactly repeatable for the same weights**: the final RL checkpoint scored 25.07 in the training
  script's evaluation and 25.54 as the packaged submission (python_math 49.0 both; arithmetic 37.0 vs 37.5, gsm8k_easy
  14.29 vs 15.65), a 0.5 point difference from batched inference.

### 6.8 Seed replicates (done, Dec 12: d12, seeds 42, 43, 44)

Each base has 2 SFT runs (frozen recipe). Seed 42 is the original run. The seed changes the initialisation of both
pretraining and SFT (`NANOCHAT_SEED`); the data order is deterministic. Figure: `docs/figures/replicates.png`.

| Tag | Seed | Mix | Min val bpb | Run 1 | Run 2 | Score | mbpp | py_math | arith | gsm8k |
|---|---|---|---|---|---|---|---|---|---|---|
| d12_web_heavy | 42 | .6/.2/.2 | 0.9954 | 23.42 | 26.20 | 24.81 | 0.55 | 58.00 | 31.50 | 9.18 |
| d12_web_heavy_s43 | 43 | .6/.2/.2 | 0.9962 | 17.94 | 19.61 | 18.78 | 1.10 | 49.25 | 16.25 | 8.50 |
| d12_web_heavy_s44 | 44 | .6/.2/.2 | 0.9952 | 18.91 | 21.33 | 20.12 | 1.65 | 51.25 | 16.00 | 11.56 |
| **web_heavy, 3 seeds** | | | sd 0.0005 | | | **21.23** (sd of bases 3.17) | 1.1 | 52.8 | 21.2 | 9.8 |
| d12_baseline | 42 | 1/0/0 | 1.0065 | 24.19 | 22.36 | 23.28 | 0.55 | 52.25 | 33.50 | 6.80 |
| d12_baseline_s43 | 43 | 1/0/0 | 1.0053 | 21.53 | 19.32 | 20.42 | 1.10 | 55.50 | 16.25 | 8.84 |
| d12_baseline_s44 | 44 | 1/0/0 | 1.0040 | 18.85 | 17.87 | 18.36 | 1.10 | 50.50 | 13.00 | 8.84 |
| **control, 3 seeds** | | | sd 0.0013 | | | **20.69** (sd of bases 2.47) | 0.9 | 52.8 | 20.9 | 8.2 |

- **Mix effect, 3 seeds.** web_heavy minus control: +0.55 (95% CI over problems [-0.89, +2.01]); the difference of the
  base means has standard error 2.32 (t = 0.24). Without arithmetic: +0.62 [-0.95, +2.29]. Per subset: mbpp_easy +0.2,
  python_math +0.1, arithmetic +0.3, gsm8k_easy +1.6. **Conclusion: at d12 and 1.32B tokens the 60/20/20 mix is not
  distinguishable from fineweb only.** The choice of web_heavy is not harmful but is not supported by a measured gain.
- **Where the noise is.** Arithmetic per run (web_heavy: 30.0, 33.0, 15.0, 17.5, 9.0, 23.0; control: 34.0, 33.0, 18.0,
  14.5, 16.5, 9.5) is bimodal and responsible for most of the score variation; python_math varies by 4.6 (web_heavy)
  and 2.5 (control) in sd across bases, gsm8k_easy by 1.6 and 1.2, mbpp_easy by 0.3 to 0.5.
- **Seed 42 is not special; the first draw was lucky and we replicated the winners.** Our seed-42 bases of the two
  mixes (24.81, 23.28) are the highest of their triples. But Badis's own seed-42 control base (same recipe, same data
  fingerprints, a different pretraining run) scored about 19 (`abl_check` 20.22 / 17.96; his s12 and s13 SFTs of it 19
  and 17 to 20), so the seed value does not explain the high scores. We replicated the two best-scoring configurations
  of the 11 mixes (selection), so regression to the mean also applies: the 11 single-seed base means of series B
  average 21.5 (range 18.3 to 24.8), the same level as the replicates (about 20 to 21). Series B and C stage-1 scores
  are therefore biased upward for these two configurations (by about 3.6 for web_heavy and 2.6 for the control, relative to
  their 3-seed means).
- **Provenance note on the control's bpb.** `results/abl/d12_baseline_pretrain.log` does not exist: the d12_baseline
  pretraining log used for its bpb (1.0065), loss and wall time is Badis's run of `runs/baseline.sh` (job 5209511,
  `/scratch/taj`), which has identical settings and data fingerprints. Our own control base (`/scratch/itaj`) was
  trained by the same script on Dec 5 to 7; its log is not in the repository (copy the SLURM output into
  `results/logs/` to complete it). The bpb of two same-recipe bases differs by about 0.001 (seed sd), so no conclusion
  changes.
- **Same settings, different outcomes.** Checked from the repository: for every run of this section the script logic
  (`runs/abl/abl_mix.sh`, d12 defaults), `NPROC` (world size 4), per-GPU batch 32 (inherited by SFT), global batch 512
  sequences, SFT recipe (`gsm8k:16,mbpp:32,tinygsm_big:1`, `C_SFT = 5.6395e16` in every result file) and the pretraining
  data fingerprints (fineweb 3ffcc40e161c, finemath 5f89612bf9f8, codeparrot 22f719bf4f29, the same on both scratch
  directories) are identical. The only intentional change is `NANOCHAT_SEED` in the replicates. Two runs with the same
  seed, code and data (ours and Badis's control bases) still differ by about 4 points, i.e. GPU non-determinism plus chaotic
  training of the base is enough to produce the whole spread.
- **bpb is a stable signal**: the sd over seeds is 0.0005 (web_heavy) and 0.0013 (control), 10 to 100 times smaller
  than the differences between depths in stage 1.
- **Consequence for earlier claims:** the web-share sweep (series B), the "web_heavy wins at 4 depths" and the
  ranking of mixes are single-seed and should be read with a 3-point base-to-base noise; series B conclusions about
  "domain data redistributes accuracy" still describe what was measured but are not individually significant.

Reading rule used: the three-seed means differ by less than two standard errors, so no mix effect is claimed.

## 7. Final decision and hand-off (updated Dec 13)

The team's submitted configuration is the d14 final run (job 5280775, `runs/experiment.sh`, config B of
[handoff_pretraining.md](handoff_pretraining.md)): d14, 4603 steps, 2.41B tokens on `final_web_heavy` (`team_v2` data),
SFT s15, RL 2e7 math tokens, C_total 2.906e18 = 96.9% of B, validation score 25.54 (packaged submission). Report text:
[report_text_pretraining.md](report_text_pretraining.md). Figures: `docs/figures/` (`python runs/abl/make_figures.py`).

What the evidence supports for the pretraining choices:

| Choice | Status |
|---|---|
| Depth d14 at the full budget | Supported by loss: d14 beats d12 by 0.009 bpb at 2.75e18 (measured), and by the stage-1 iso-FLOP curve plus the C^0.5 rule (predicted 0.010). Downstream benefit over d12: +3.5 on the SFT score with the same SFT/RL recipe, but compared with a different (fineweb-only, 1/3-budget) d12 base, not significant. |
| Mixture 60/20/20 instead of fineweb only | Not supported by a measurable score gain (3-seed difference +0.55 +/- 2.3). It does not hurt and adds code and math pages (gsm8k_easy +1.6); it was chosen from the single-seed ranking. Honest reading: neutral. |
| d12 as the iso-FLOP optimum at 1/3 budget | Supported by bpb (robust to seed). |
| `_xl` data sources, no repetition | Supported: all sources at epoch 1. |

What the evidence does not support: that any mix ranking from series B is real, or that web_heavy beats fineweb only
at any depth.

## 8. Status and open items (Dec 13, after cross-checking the report against `results/`)

**Verification done.** The score, subset, bpb, loss, wall-time and epoch values of every table in sections 4.2, 4.2 (pretraining
facts), 6.4, 6.7 and 6.8, the delta tables with their bootstrap intervals and the compute ledger were recomputed from
`results/abl/` and match the report (differences below the rounding). Exceptions fixed on Dec 13: the control's
bpb/loss/wall time come from Badis's identical run (6.8), the series A rows s15/s16 and the SFT decision text were stale,
and the ledger lacked our own baseline run and Badis's later runs. The fixed files of the starter kit (evaluation, data
pipeline, tokenizer, optimizer, RL, SFT tasks, `data/val`) are byte-identical to the starter apart from line endings;
the only changed starter file is `nanochat/common.py` (`NANOCHAT_SEED`, default 42, behaviour unchanged).

**Known gaps and inconsistencies.**
- `results/analysis/analysis.md` and `scripts/analyze_results.py` (Badis) predate the replicates. Their "significant" rule uses
  the SFT noise only (sigma_train 1.17, threshold 3.3 points); with base-to-base noise (2.5 to 3.2 per base) the rows
  "Size: d12 -> d14 (1/3 B): yes" and "Control: d12_baseline re-run: yes" should read "no" and be explained by seeds.
  `docs/experiments.md` still says the control gap comes from "his checkpoint or his built data (md5 check pending)":
  the pretraining data fingerprints are identical on both scratch directories, so it is base-to-base variation.
- Our own baseline's SLURM log (Dec 5-7) is not in the repository (the report uses Badis's identical run for its bpb).
- SFT/eval GPU-hours are not filled in (`sacct`).
- Series B and C stage 1 are single-seed except the two replicated d12 configurations; they used SFT s13, not the final
  s15.
- The mixture choice for the final run (60/20/20) is neutral in our data (6.8); the final run's design is justified by the
  loss at the full budget (d14), not by a measured mix effect.

**Remaining before the Dec 17 deadline (from the PDF checklist, owner in brackets).**
1. Reproducibility run: `runs/experiment.sh` from scratch on a fresh `NANOCHAT_BASE_DIR` (the final job reused built data
   and was run on Badis's scratch), then `evaluate --submission` (Badis). It builds the whole `team_v2` config including
   sources the final model does not use (`finemath`, `codeparrot`, `tinygsm`, `smoltalk`, ...); consider trimming with `--only`
   if build time is a concern.
2. Fill `how_used` and `notes` of `submission/data_card.json`; `make_submission` must print no data warnings (Badis).
3. Team README (the repository README is still the starter's), tag the final commit (Badis, Dec 16).
4. Report (4 pages, Zeineb): feed her `docs/report_text_pretraining.md`, `docs/report_text_sft_rl.md`, `docs/figures/`,
   the compute table (section 2) and `results/data_report.txt`; SFT sources' decontamination counts must be pulled from
   their manifests (Ilias, on Kuma: `python -m scripts.prepare_data --list` or the `manifest.json` files).
5. Ilias: copy the baseline SLURM log, run `sacct` for the GPU-hours, push this documentation.
6. Freeze: no new experiments after Dec 14.

## 9. What the final report needs from this work

- The two tables of 4.2 (scores and deltas), the replicate table (6.8), the compute table of section 2 and the epoch/repetition table.
- Figures: `replicates.png` (base-to-base noise), `isoflop_size.png` (bpb and score vs size), `mix_scores.png`, `mix_subsets.png`.
- Statements to make honestly: base-to-base noise of 2.5 to 3.2 points; no measurable mix effect after 3 seeds;
  d14 better than d12 by loss at the full budget, with downstream benefit not significant.
- Decontamination counts per source are in `results/data_report.txt` (finemath 7 and finemath_xl 16 documents
  removed, fineweb and codeparrot 0; the SFT sources' counts are in their manifests, not yet pulled).
