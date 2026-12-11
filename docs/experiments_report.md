# Experiments report (working document for the final report)

Status: Dec 11, 2026 (final for the pretraining part; GPU time is exhausted, so the planned seed replicates and the
full-budget runs were not run). Covers every experiment run so far: **series A**, SFT-recipe ablations on the baseline base model
(Badis, curated log in [experiments.md](experiments.md)), **series B**, pretraining data-mix ablations (Ilias;
10 mixes plus the fineweb-only control), and **series C stage 1**, model size at equal FLOPs (Ilias; d10, d12, d14,
d16 on two mixes).
All numbers are on the validation suite (`data/val`, 638 problems) with the official solver (greedy, 512 tokens).
Score = mean of the 4 subset accuracies (= 0.5 math + 0.5 code).

## 0. Headline findings

1. **No pretraining mix significantly beats fineweb-only** under the frozen SFT recipe (series B, section 4). The
   control scores 23.28; the best mix (web_heavy) scores 24.81 (+1.5, 95% CI [-0.8, +4.0] from problem sampling alone).
   Nine of the ten mixes are nominally *below* the control, and the spread of all 11 base models (sd 1.9 points) is
   only about twice what SFT noise alone would give.
2. **Domain data redistributes accuracy instead of adding it.** Compared with the control, mixes with math/code
   pages tend to raise gsm8k_easy (+1 to +8.5, 9 of 10 mixes), python_math (up to +5.8) and mbpp_easy (up to +4.4), but
   lose 2 to 23 points on arithmetic (all 10 mixes), which is 25% of the score. The code family improves in 7 of 10
   mixes (+0.2 to +4.8); the math family drops in 9 of 10.
3. **Run-to-run noise is as large as most effects, and pretraining noise looks large.** Two SFTs of the same base
   differ by 1.5 points on average (max 2.8) in score and up to 6.5 points on arithmetic. The web-share sweep (new, 4.5)
   is non-monotone: 0.6 web scores 24.81, 0.8 scores **18.30**, 0.9 scores 22.12, 1.0 scores 23.28. The 0.8 run has a
   normal training curve (final loss 3.160, between its neighbours 3.135 and 3.176), so the 5-point dip is best explained
   by pretraining/SFT chaos on arithmetic (14.0 vs 29.5 to 33.5 for its neighbours), not by the mix. The *pretraining*
   noise (rerunning the same mix) is still not measured and is the main gap before choosing the final mix.
4. **Data volume is a constraint.** Mixes with a large share of codeparrot or finemath already repeat those sources at
   1.32B tokens (codeparrot up to 3 epochs, finemath up to 2). At the final token budget the repetition will be
   worse.
5. (Series A, Badis) At a fixed SFT budget, **diverse SFT data beats repetition** (84K unique TinyGSM instead of 21K x4:
   python_math 17 -> 39.5), and SmolTalk/MetaMathQA-style prose answers suppress calculator use on arithmetic.
6. (Series C stage 1, section 6) **At 1.02e18 FLOPs the best model size is d12**: validation bpb has its minimum at
   d12.4 to d12.8 for both mixes (fitted), and d12 has the best score for both. The curve is flat (0.012 bpb across a
   3.4x range of parameters), and the score advantage of d12 comes mostly from arithmetic.
7. (Series C stage 1) **web_heavy (.6/.2/.2) beats the fineweb-only control at all four depths** (+4.75, +1.53,
   +0.37, +3.46 points; mean +2.5), the most consistent evidence so far for a mix effect. Mostly python_math (+0.8 to
   +18.8) and gsm8k_easy (+2 to +3.4), partly offset by arithmetic (-2 to -4.5 at d12 to d16).

Correction to an earlier chat message: I first compared the mixes with Badis's s13 numbers (about 18.3) and said all
mixes beat the fineweb-only control. With the control re-run in the same runner (23.28), that is wrong. See 4.2 for the
unexplained 5-point gap between these two controls.

## 1. Common protocol

| Item | Value |
|---|---|
| Hardware | SCITAS Kuma, partition `l40s`, 4x NVIDIA L40S (bf16, no Flash Attention 3, SDPA fallback), account `cs-433` |
| Model | d12: 12 layers, width 768, context 1024, 32,768-token fixed tokenizer, `window-pattern=L` |
| Pretraining length | 2,520 steps x 512 sequences x 1,024 tokens = 1.321B tokens (12 tokens per scaling parameter), `C_pretrain = 1.022e18` (34.1% of B) |
| SFT (series B, frozen) | `gsm8k:16,mbpp:32,tinygsm_big:1`, `--device-batch-size=32 --val-every=-1`, warm-started optimizer, same 4 GPUs as pretraining, `C_SFT = 5.64e16` (1.88% of B) |
| Evaluation | `scripts.evaluate`, greedy, 1 sample, 512 new tokens, deterministic. Saved per-problem outputs (`.jsonl`) |
| Seeds | init and global torch seed 42 (`nanochat/common.py`), data build seed 1337; GPU kernels are non-deterministic, so reruns differ |
| Replication | series B: every base model gets **2 SFT + eval runs** (`SFT_RUNS=2`); we report the mean |
| Isolation | only the pretraining mixture changes between series B runs; model, steps, seed, SFT and evaluation are identical |
| Selection data | the validation suite is for evaluation and model selection only, never training |

Statistical caveats used throughout:
- **Sampling error** of one subset (n = 91 to 200) is up to about +/-3.5 points (one problem = 0.5 to 1.1 points).
- **SFT noise**: from series B (11 bases), the sd of one run's score around its base's mean is about 1.2 points; the
  mean of 2 runs has about 0.8. The two runs share the same base, so SFT replication says nothing about pretraining noise.
- **Pretraining noise**: not measured by a direct replicate yet. Indirect evidence: web80 sits 4 to 6 points below its
  web-share neighbours (web_heavy, web90, control) without any sign of a bad training run. A paired comparison of two
  models is only trusted when the difference exceeds roughly 4 to 5 points of score, or when it is large on a subset
  and consistent across several mixes.
- The bootstrap intervals below resample *problems* only, so they are lower bounds on the true uncertainty.
- Pretraining `val_bpb` is measured on each run's own mixture validation split, so it is **not comparable across
  mixes** and is reported only as a training sanity check.

## 2. Compute ledger (exploration, not counted in B)

| Item | Runs | FLOPs | Wall time (4x L40S) |
|---|---|---|---|
| Series A: baseline pretraining | 1 | 1.022e18 | 40.6 min |
| Series A: 16 SFT runs | 16 | 6.837e17 (from experiments.md) | fill from `sacct` |
| Series B: control re-SFT (d12_baseline) | 2 SFT | 1.13e17 | fill from `sacct` |
| Series B: 10 pretrainings | 10 | 1.022e19 | 405.3 min total = 27.0 GPU-hours |
| Series B: 20 SFT (10 bases x 2) | 20 | 1.128e18 | fill from `sacct` (a few minutes each, evaluation 15 s) |
| Series C stage 1: 6 pretrainings (d10, d14, d16 x 2 mixes) | 6 | 6.134e18 | 244.7 min total = 16.3 GPU-hours |
| Series C stage 1: 12 SFT (6 bases x 2) | 12 | 9.47e17 | fill from `sacct` |
| **Total exploration so far** | | **about 2.03e19** (6.8x B) | **about 43 GPU-h pretraining + SFT/eval time** |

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
| s15/s16 | TinyGSM xl (350K, 700K) | where does it saturate? | not run | defined in `runs/sft_sweep.sh`, no results yet |

Decision carried into series B: SFT = s13 (`gsm8k:16,mbpp:32,tinygsm_big:1`). Open item: its two measured scores
(19.45 and 17.21) are 5 points below the control re-run in series B on the same base and nominal recipe (section 4.2).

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

- Pretraining noise unmeasured by a direct replicate; one pretraining per mix; SFT replicates share a base
  (correlated). The web80 result suggests base-to-base variation of 3 to 5 points in score, mostly through arithmetic.
- Control discrepancy (4.2) shows SFT noise may be about 3 points.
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
| 1 | ~~Re-run pretraining (seeds 43, 44) of web80, web_heavy and the control~~ **not run, no GPU time** (`runs/abl/submit_replicates.sh` is ready) | would measure pretraining noise | 4 x about 50 min on 4 GPUs |
| 2 | Re-run SFT of the control with `runs/sft_sweep.sh` settings | explains the 18.3 vs 23.3 gap | about 15 min |
| 3 | ~~Fineweb-dominant mixes .8/.1/.1 and .9/.05/.05~~ done (B9, B10): no trend | | |
| 4 | Per-source held-out bpb of all bases on fixed fineweb, finemath and codeparrot validation files | a comparable pretraining signal across mixes | few minutes per model, script to write |
| 5 | Repetition check at the final budget: tokens per source from the manifests | the final run uses up to 3x more tokens | CPU only |
| 6 | Free fineweb filter (`language_score`) | optional lever | one data build + run |
| 7 | Model size sweep: stage 1 done (section 6.4); stage 2 (full budget) **not run, no GPU time**; extrapolated choice in section 7 | choose depth by Dec 12 | stage 2: about 2 x 2 h of 4-GPU time |

Hand-off to Badis by Dec 12: depth, iterations, mixture file, data config, and the exact `base_train` command, plus the
expected `C_pretrain`. Currently the evidence does not separate mixes: web_heavy (24.8), the control (23.3) and web90 (22.1) are statistically
tied, and web80 (18.3) is probably a bad draw. Until the priority-1 replicate is done, a safe hand-off is web_heavy
(.6/.2/.2) or the control, with the caveat that the domain data's real benefit (python_math, gsm8k, mbpp) has to be
weighed against its arithmetic loss. At 3x more tokens, web_heavy (0.6 web) needs about 1.6B tokens each of finemath
and codeparrot after cropping, so check the manifests before choosing it.

## 6. Series C: model size versus training length (owner: Ilias; stage 1 done, stage 2 not run for lack of GPU time)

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
- **H8 (mix and size): web_heavy beats the control at every depth** (+4.75, +1.53, +0.37, +3.46; mean +2.5). The gains
  are in python_math (+0.8 to +18.8) and gsm8k_easy (+2 to +3.4 at d10 to d14, -2.0 at d16), while arithmetic is lower
  at d12 to d16 (-2 to -4.5) and higher at d10. All four runs share seed 42 and the same SFT, so the four differences
  are not independent, and some are inflated by weak control bases (d10 repetition, d16 python_math collapse).
  Together with series B this is the strongest evidence for choosing a domain mix (web_heavy) over fineweb only, but
  one pair is within noise (d14, +0.4) and the pretraining noise is still unmeasured.
- **H6 (optimum moves to d14 at 2.75e18) is untested**; it needs stage 2. With the flat stage-1 curve, a shift of
  about 1.6x in parameters (d12.4 to d12.8 becomes about d14.5 to d15) is plausible but only a prior.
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
   the final word and must be reported. Series B showed 3 epochs of code did not hurt (`no_web` 22.9, `code_heavy`
   22.2), and data-constrained scaling results (Muennighoff et al. 2023) report little loss for a few epochs.
2. **Which depth for the final run?** Evidence so far supports d12 (bpb optimum 12.4 to 12.8, best score) with
   web_heavy. Stage 2 would test whether d14 is better at 2.75e18 (H6). The decision rule stays: bpb first, score second.
3. **Reduced stage 2.** To fit the Dec 12 hand-off, run only d12 and d14 on web_heavy at the full budget (about 2 x 2 h of
   4-GPU time) after the data is built; d16 is dominated at stage 1 and would need only a quick check if time allows.
4. **Replicates remain the main gap.** Pretraining noise is not measured. Four seed replicates (d12 web_heavy and the
   control, seeds 43 and 44, `runs/abl/submit_replicates.sh`, tags `d12_<mix>_s43`, `_s44`) are planned; they turn the
   +1.5 (d12) into a statement. The 4/4 sign pattern above is suggestive only.

### 6.7 Ledger of stage 2 (not run: team GPU time exhausted on Dec 11)

Mixture `final_web_heavy` (fineweb_xl .6, finemath_xl .2, codeparrot_xl .2); submit with
`bash runs/abl/submit_size.sh full final_web_heavy d12 d14`. Fill the epoch counters from the logs.

| Tag | Depth | Steps | Tokens | C_pretrain | Epochs fw / fm / cp | Min val bpb | Run 1 | Run 2 | Score |
|---|---|---|---|---|---|---|---|---|---|
| d12_final_web_heavy_full | 12 | 6778 | 3.55B | 2.75e18 | | | | | |
| d14_final_web_heavy_full | 14 | 4603 | 2.41B | 2.75e18 | | | | | |

d16 (3257 steps) is not planned: it was dominated at stage 1. Estimated cost: about 2 x 110 min of 4-GPU time (about
15 GPU-hours), plus the data build on CPU (done).

### 6.8 Replicates (not run: team GPU time exhausted on Dec 11)

| Tag | Seed | Mix | Min val bpb | Run 1 | Run 2 | Score |
|---|---|---|---|---|---|---|
| d12_web_heavy | 42 | .6/.2/.2 | 0.9954 | 23.42 | 26.20 | 24.81 |
| d12_web_heavy_s43 | 43 | .6/.2/.2 | | | | |
| d12_web_heavy_s44 | 44 | .6/.2/.2 | | | | |
| d12_baseline | 42 | 1/0/0 | 1.0065 | 24.19 | 22.36 | 23.28 |
| d12_baseline_s43 | 43 | 1/0/0 | | | | |
| d12_baseline_s44 | 44 | 1/0/0 | | | | |

Reading rule: the sd across seeds of one mix is the base-to-base noise; web_heavy beats the control if its three-seed
mean exceeds the control's by more than about twice the pooled standard error.

## 7. Final decision and hand-off (Dec 11)

The pretraining work is closed with the experiments above; no further GPU runs. Full hand-off, commands and fallbacks:
[handoff_pretraining.md](handoff_pretraining.md). Report text: [report_text_pretraining.md](report_text_pretraining.md).
Figures: `docs/figures/` (`python runs/abl/make_figures.py`).

| | Configuration A (measured) | Configuration B (extrapolated, recommended if a final run is possible) |
|---|---|---|
| Mixture | `abl_web_heavy` (fineweb .6, finemath .2, codeparrot .2) on `team_v1` sources | `final_web_heavy` on the `_xl` sources of `team_v2` |
| Model / steps | d12, 2520 steps, 1.32B tokens | d14, 4603 steps, 2.41B tokens |
| C_pretrain | 1.022e18 (34.1% of B) | 2.75e18 (91.7% of B) |
| Evidence | score 24.81 (23.42, 26.20), bpb 0.9954 | not run; N_opt grows as C^0.5, predicted about 0.010 bpb better than d12 |

What the evidence supports: domain data in pretraining (60/20/20) is better than or equal to fineweb only at all four
depths; d12 is the iso-FLOP optimum at 1.02e18; the ranking among the 11 mixes is within noise; arithmetic drives most of
the differences. What it does not support: any claim about the full-budget optimum (untested), or the size of
base-to-base noise (no replicates).

## 8. What the final report needs from this work

- The two tables of 4.2 (scores and deltas), the compute table of section 2 and the epoch/repetition table.
- Figures: score per mix with the 2 runs as points and the control as a line; subset bars per mix (shows the
  arithmetic vs gsm8k/mbpp trade-off); score versus FLOPs for series A and B.
- Statements to make honestly: noise level and the lack of significance; negative result for domain mixes at this
  scale; decontamination counts per source are in `results/data_report.txt` (finemath 7 and finemath_xl 16 documents
  removed, fineweb and codeparrot 0; the SFT sources' counts are in their manifests, not yet pulled).
