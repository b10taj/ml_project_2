# Statistical and error analysis of the validation results

Validation suite: 638 problems (math/arithmetic n=200, math/gsm8k_easy n=147, code/mbpp_easy n=91, code/python_math n=200).
95% CIs: bootstrap over problems (10000 resamples, stratified by subset). They measure the
uncertainty from the finite problem set (what changes on a new set of problems such as the hidden test set),
not the training noise, which section 3 measures separately.

## 1. Scores with 95% confidence intervals

| run | S [95% CI] | SE | arithmetic | gsm8k_easy | mbpp_easy | python_math |
|---|---|---|---|---|---|---|
| abl/d10_baseline_sft1 | 19.71 [17.24, 22.24] | 1.28 | 21.0 | 8.8 | 0.0 | 49.0 |
| abl/d10_baseline_sft2 | 18.59 [16.23, 21.06] | 1.23 | 16.5 | 4.8 | 1.1 | 52.0 |
| abl/d10_web_heavy_sft1 | 22.48 [19.89, 25.10] | 1.33 | 26.5 | 6.8 | 1.1 | 55.5 |
| abl/d10_web_heavy_sft2 | 25.33 [22.49, 28.18] | 1.46 | 30.5 | 13.6 | 2.2 | 55.0 |
| abl/d12_balanced_sft1 | 20.50 [17.98, 23.11] | 1.31 | 18.0 | 10.9 | 1.1 | 52.0 |
| abl/d12_balanced_sft2 | 19.50 [17.03, 21.93] | 1.25 | 19.5 | 7.5 | 0.0 | 51.0 |
| abl/d12_baseline_s43_sft1 | 21.53 [19.00, 24.02] | 1.30 | 18.0 | 9.5 | 1.1 | 57.5 |
| abl/d12_baseline_s43_sft2 | 19.32 [16.87, 21.82] | 1.25 | 14.5 | 8.2 | 1.1 | 53.5 |
| abl/d12_baseline_s44_sft1 | 18.85 [16.44, 21.31] | 1.24 | 16.5 | 6.8 | 1.1 | 51.0 |
| abl/d12_baseline_s44_sft2 | 17.87 [15.46, 20.36] | 1.25 | 9.5 | 10.9 | 1.1 | 50.0 |
| abl/d12_baseline_sft1 | 24.19 [21.53, 26.91] | 1.38 | 34.0 | 8.2 | 1.1 | 53.5 |
| abl/d12_baseline_sft2 | 22.36 [19.90, 24.94] | 1.30 | 33.0 | 5.4 | 0.0 | 51.0 |
| abl/d12_code_heavy_sft1 | 21.25 [18.63, 23.93] | 1.35 | 13.0 | 14.3 | 2.2 | 55.5 |
| abl/d12_code_heavy_sft2 | 23.23 [20.53, 25.95] | 1.38 | 19.5 | 16.3 | 1.1 | 56.0 |
| abl/d12_cp30_sft1 | 20.61 [18.15, 23.07] | 1.26 | 16.0 | 8.8 | 1.1 | 56.5 |
| abl/d12_cp30_sft2 | 18.35 [16.03, 20.64] | 1.18 | 9.5 | 6.8 | 1.1 | 56.0 |
| abl/d12_final_web_heavy_full_sft1 | 20.06 [17.53, 22.78] | 1.34 | 21.5 | 12.2 | 0.0 | 46.5 |
| abl/d12_final_web_heavy_full_sft2 | 19.27 [16.69, 21.95] | 1.34 | 13.5 | 15.0 | 1.1 | 47.5 |
| abl/d12_fm30_sft1 | 20.24 [17.67, 22.85] | 1.33 | 14.0 | 12.2 | 2.2 | 52.5 |
| abl/d12_fm30_sft2 | 20.96 [18.37, 23.63] | 1.34 | 20.0 | 12.2 | 1.1 | 50.5 |
| abl/d12_math_heavy_sft1 | 22.70 [20.02, 25.49] | 1.39 | 12.0 | 14.3 | 5.5 | 59.0 |
| abl/d12_math_heavy_sft2 | 20.41 [17.82, 23.01] | 1.33 | 9.0 | 12.2 | 4.4 | 56.0 |
| abl/d12_mental_sft1 | 22.09 [19.32, 24.90] | 1.42 | 18.5 | 10.9 | 5.5 | 53.5 |
| abl/d12_mental_sft2 | 20.96 [18.35, 23.64] | 1.36 | 19.0 | 9.5 | 3.3 | 52.0 |
| abl/d12_no_web_sft1 | 23.31 [20.64, 25.98] | 1.37 | 19.5 | 8.8 | 4.4 | 60.5 |
| abl/d12_no_web_sft2 | 22.51 [19.80, 25.28] | 1.39 | 19.5 | 12.2 | 3.3 | 55.0 |
| abl/d12_web80_sft1 | 18.84 [16.42, 21.29] | 1.24 | 15.0 | 8.8 | 0.0 | 51.5 |
| abl/d12_web80_sft2 | 17.76 [15.38, 20.21] | 1.24 | 13.0 | 4.8 | 3.3 | 50.0 |
| abl/d12_web90_sft1 | 22.29 [19.72, 24.85] | 1.31 | 29.5 | 8.2 | 0.0 | 51.5 |
| abl/d12_web90_sft2 | 21.94 [19.28, 24.58] | 1.35 | 29.5 | 8.2 | 1.1 | 49.0 |
| abl/d12_web_heavy_s43_sft1 | 17.94 [15.45, 20.40] | 1.26 | 15.0 | 8.2 | 1.1 | 47.5 |
| abl/d12_web_heavy_s43_sft2 | 19.61 [17.12, 22.13] | 1.28 | 17.5 | 8.8 | 1.1 | 51.0 |
| abl/d12_web_heavy_s44_sft1 | 18.91 [16.35, 21.46] | 1.30 | 9.0 | 12.9 | 2.2 | 51.5 |
| abl/d12_web_heavy_s44_sft2 | 21.33 [18.73, 24.00] | 1.34 | 23.0 | 10.2 | 1.1 | 51.0 |
| abl/d12_web_heavy_sft1 | 23.42 [20.79, 26.05] | 1.34 | 30.0 | 8.2 | 0.0 | 55.5 |
| abl/d12_web_heavy_sft2 | 26.20 [23.50, 28.93] | 1.37 | 33.0 | 10.2 | 1.1 | 60.5 |
| abl/d14_baseline_sft1 | 21.10 [18.59, 23.63] | 1.29 | 20.0 | 6.8 | 1.1 | 56.5 |
| abl/d14_baseline_sft2 | 20.00 [17.46, 22.56] | 1.29 | 15.0 | 10.9 | 1.1 | 53.0 |
| abl/d14_web_heavy_sft1 | 20.85 [18.27, 23.49] | 1.32 | 16.0 | 10.2 | 2.2 | 55.0 |
| abl/d14_web_heavy_sft2 | 20.99 [18.34, 23.72] | 1.37 | 12.0 | 11.6 | 4.4 | 56.0 |
| abl/d16_baseline_sft1 | 16.47 [14.01, 18.89] | 1.25 | 15.0 | 10.9 | 0.0 | 40.0 |
| abl/d16_baseline_sft2 | 18.42 [15.94, 21.08] | 1.31 | 17.5 | 11.6 | 1.1 | 43.5 |
| abl/d16_web_heavy_sft1 | 21.60 [19.06, 24.15] | 1.30 | 15.0 | 10.2 | 2.2 | 59.0 |
| abl/d16_web_heavy_sft2 | 20.22 [17.84, 22.66] | 1.22 | 8.5 | 8.2 | 2.2 | 62.0 |
| abl_check/d12_baseline_sft1 | 20.22 [17.75, 22.77] | 1.29 | 18.5 | 10.9 | 0.0 | 51.5 |
| abl_check/d12_baseline_sft2 | 17.96 [15.50, 20.45] | 1.25 | 15.5 | 6.1 | 2.2 | 48.0 |
| final/d12_dryrun_rl | 23.37 [20.88, 25.87] | 1.28 | 25.5 | 7.5 | 0.0 | 60.5 |
| final/d12_dryrun_sft | 22.31 [19.93, 24.79] | 1.25 | 12.5 | 9.5 | 2.2 | 65.0 |
| final/d14_final_rl | 25.07 [22.30, 27.86] | 1.42 | 37.0 | 14.3 | 0.0 | 49.0 |
| final/d14_final_sft | 25.82 [23.07, 28.63] | 1.42 | 19.0 | 15.0 | 3.3 | 66.0 |
| outputs/sft_d12_baseline_s0_ref |  7.35 [ 5.68,  9.16] | 0.89 | 1.5 | 3.4 | 0.0 | 24.5 |
| outputs/sft_d12_baseline_s1_nochat |  4.43 [ 3.06,  5.90] | 0.72 | 14.0 | 2.7 | 0.0 | 1.0 |
| rl/d12_baseline_s15_tgxl_half_r1_both | 23.88 [21.35, 26.53] | 1.32 | 24.5 | 6.8 | 2.2 | 62.0 |
| rl/d12_baseline_s15_tgxl_half_r2_math | 25.72 [23.17, 28.35] | 1.32 | 27.0 | 10.9 | 0.0 | 65.0 |
| rl/d12_baseline_s15_tgxl_half_r3_math4e7 | 24.03 [21.47, 26.59] | 1.30 | 18.5 | 13.6 | 0.0 | 64.0 |
| rl/d12_baseline_s15_tgxl_half_r4_math8e7 | 22.70 [20.21, 25.25] | 1.30 | 14.5 | 14.3 | 0.0 | 62.0 |
| rl/d12_baseline_s15_tgxl_half_r5_math1e7 | 23.30 [20.71, 25.99] | 1.35 | 17.0 | 13.6 | 1.1 | 61.5 |
| rl/d12_baseline_s15_tgxl_half_r6_math2e7b | 25.63 [23.09, 28.20] | 1.32 | 28.5 | 9.5 | 0.0 | 64.5 |
| sweep/d12_baseline_s10_magic | 15.08 [12.67, 17.57] | 1.25 | 16.0 | 6.1 | 2.2 | 36.0 |
| sweep/d12_baseline_s11_all | 12.02 [ 9.90, 14.23] | 1.10 | 3.0 | 7.5 | 1.1 | 36.5 |
| sweep/d12_baseline_s12_tg2x | 17.87 [15.49, 20.29] | 1.24 | 17.0 | 7.5 | 0.0 | 47.0 |
| sweep/d12_baseline_s13_tgfull | 19.45 [17.00, 21.89] | 1.24 | 19.0 | 6.8 | 0.0 | 52.0 |
| sweep/d12_baseline_s14_meta_small | 14.14 [11.98, 16.40] | 1.13 | 6.0 | 5.4 | 1.1 | 44.0 |
| sweep/d12_baseline_s15_tgxl_half | 22.17 [19.72, 24.65] | 1.26 | 12.0 | 11.6 | 1.1 | 64.0 |
| sweep/d12_baseline_s16_tgxl_full | 22.14 [19.67, 24.63] | 1.27 | 14.5 | 8.8 | 2.2 | 63.0 |
| sweep/d12_baseline_s6_4x |  6.03 [ 4.33,  7.92] | 0.91 | 2.5 | 5.4 | 2.2 | 14.0 |
| sweep/d12_baseline_s7_nochat_long |  9.42 [ 7.40, 11.51] | 1.05 | 15.5 | 4.1 | 1.1 | 17.0 |
| sweep/d12_baseline_s8_tgbig | 14.42 [12.16, 16.78] | 1.17 | 13.0 | 4.1 | 1.1 | 39.5 |
| sweep/d12_baseline_s9_meta | 13.67 [11.45, 15.96] | 1.15 | 1.0 | 11.6 | 1.1 | 41.0 |

## 2. Paired comparisons (B minus A, same problems)

Delta CI: paired bootstrap (the same resampled problems for both runs). *Significant* = the CI excludes 0
**and** |Delta| > 2 x sqrt(2) x sigma_train = 3.33 points (training noise of
a difference of two runs, section 3). Runs written `a+b` are the mean of 2 replicates (their training noise
is smaller by sqrt(2), so the test is conservative for them).

| comparison | A | B | Delta S [95% CI] | fixed / broken | significant |
|---|---|---|---|---|---|
| SFT: drop smoltalk (equal FLOPs) | 7.35 | 9.42 |  2.07 [-0.66,  4.77] | 64 / 49 | no |
| SFT: baseline recipe -> best recipe s15 | 7.35 | 22.17 | 14.82 [11.84, 17.78] | 135 / 22 | yes |
| SFT: 2x TinyGSM (s15 -> s16) | 22.17 | 22.14 | -0.03 [-2.88,  2.86] | 56 / 56 | no |
| RL: 2e7 math tokens on s15 | 22.17 | 25.72 |  3.56 [ 0.60,  6.54] | 79 / 49 | yes |
| RL: math+code -> math only | 23.88 | 25.72 |  1.85 [-0.99,  4.70] | 64 / 49 | no |
| RL dose: 1e7 -> 2e7 | 23.30 | 25.72 |  2.42 [-0.67,  5.43] | 75 / 53 | no |
| RL dose: 2e7 -> 4e7 | 25.72 | 24.03 | -1.69 [-4.80,  1.26] | 60 / 75 | no |
| RL dose: 4e7 -> 8e7 | 24.03 | 22.70 | -1.33 [-3.95,  1.38] | 48 / 59 | no |
| RL replicate (same recipe) | 25.72 | 25.63 | -0.09 [-2.65,  2.42] | 46 / 46 | no |
| Final pipeline dry run: SFT -> RL | 22.31 | 23.37 |  1.07 [-1.85,  3.92] | 66 / 54 | no |
| Final run (d14, full budget): SFT -> RL | 25.82 | 25.07 | -0.74 [-4.20,  2.67] | 82 / 84 | no |
| Final base (d14, web_heavy, 0.92 B) vs d12 fineweb 1/3 B, same SFT s15 | 22.17 | 25.82 |  3.65 [ 0.59,  6.83] | 77 / 52 | yes |
| Final run vs dry run (d12 base, same SFT+RL) | 23.37 | 25.07 |  1.70 [-1.69,  5.14] | 96 / 86 | no |
| Final run vs best ablation r2 (d12 base) | 25.72 | 25.07 | -0.65 [-3.93,  2.69] | 80 / 87 | no |
| Pretraining mix: fineweb -> web_heavy (d12) | 23.28 | 24.81 |  1.53 [-0.81,  3.87] | 122 / 104 | no |
| Size: d10 -> d12 (web_heavy, 1/3 B) | 23.90 | 24.81 |  0.91 [-1.45,  3.17] | 114 / 102 | no |
| Size: d12 -> d14 (web_heavy, 1/3 B) | 24.81 | 20.92 | -3.89 [-6.36, -1.41] | 86 / 133 | yes |
| Size: d14 -> d16 (web_heavy, 1/3 B) | 20.92 | 20.91 | -0.01 [-2.40,  2.42] | 94 / 99 | no |
| Control: d12_baseline re-run | 23.28 | 19.09 | -4.19 [-6.44, -1.86] | 81 / 132 | yes |
| Pretraining mix: fineweb -> web_heavy (d12, seeds 42+43+44) | 20.69 | 21.23 |  0.55 [-0.86,  1.96] | 165 / 156 | no |
| Pretraining budget: 1/3 B (3 seeds) -> 0.92 B (_xl data), d12 web_heavy | 21.23 | 19.66 | -1.57 [-3.56,  0.41] | 138 / 201 | no |

## 3. Training noise (same recipe, two runs)

| replicate pair | Delta S |
|---|---|
| abl/d10_baseline_sft1 vs d10_baseline_sft2 | -1.12 |
| abl/d10_web_heavy_sft1 vs d10_web_heavy_sft2 | +2.85 |
| abl/d12_balanced_sft1 vs d12_balanced_sft2 | -1.00 |
| abl/d12_baseline_s43_sft1 vs d12_baseline_s43_sft2 | -2.22 |
| abl/d12_baseline_s44_sft1 vs d12_baseline_s44_sft2 | -0.98 |
| abl/d12_baseline_sft1 vs d12_baseline_sft2 | -1.83 |
| abl/d12_code_heavy_sft1 vs d12_code_heavy_sft2 | +1.99 |
| abl/d12_cp30_sft1 vs d12_cp30_sft2 | -2.26 |
| abl/d12_final_web_heavy_full_sft1 vs d12_final_web_heavy_full_sft2 | -0.80 |
| abl/d12_fm30_sft1 vs d12_fm30_sft2 | +0.73 |
| abl/d12_math_heavy_sft1 vs d12_math_heavy_sft2 | -2.28 |
| abl/d12_mental_sft1 vs d12_mental_sft2 | -1.14 |
| abl/d12_no_web_sft1 vs d12_no_web_sft2 | -0.80 |
| abl/d12_web80_sft1 vs d12_web80_sft2 | -1.07 |
| abl/d12_web90_sft1 vs d12_web90_sft2 | -0.35 |
| abl/d12_web_heavy_s43_sft1 vs d12_web_heavy_s43_sft2 | +1.67 |
| abl/d12_web_heavy_s44_sft1 vs d12_web_heavy_s44_sft2 | +2.42 |
| abl/d12_web_heavy_sft1 vs d12_web_heavy_sft2 | +2.78 |
| abl/d14_baseline_sft1 vs d14_baseline_sft2 | -1.10 |
| abl/d14_web_heavy_sft1 vs d14_web_heavy_sft2 | +0.14 |
| abl/d16_baseline_sft1 vs d16_baseline_sft2 | +1.94 |
| abl/d16_web_heavy_sft1 vs d16_web_heavy_sft2 | -1.39 |
| abl_check/d12_baseline_sft1 vs d12_baseline_sft2 | -2.27 |
| rl/d12_baseline_s15_tgxl_half_r2_math vs d12_baseline_s15_tgxl_half_r6_math2e7b | -0.09 |

sigma_train (std of one run, sqrt(mean(Delta^2) / 2) over 24 pairs) = **1.18 points**.
Problem-sampling SE of one run (median over runs, section 1) = **1.30 points**.

### Pretraining-seed noise (same pretraining recipe, different seeds; each base = mean of its 2 SFT runs)

| recipe | S per seed | mean | std |
|---|---|---|---|
| d12 fineweb (Ilias seeds 42, 43, 44; our run) | 23.28, 20.42, 18.36, 19.09 | 20.29 | 2.17 |
| d12 web_heavy (seeds 42, 43, 44) | 24.81, 18.78, 20.12 | 21.23 | 3.17 |

Pooled std of one base (2 SFT runs averaged) = **2.61 points** (5 degrees of freedom);
removing the SFT noise (sigma_train^2 / 2) leaves a pretraining-seed std of **2.48 points**.
A difference of two single-seed bases is significant only above 2 x sqrt(2) x 2.61 = 7.39 points. The *significant* column of section 2 only accounts for the SFT noise, so it overstates comparisons between different pretraining runs (mix, size, control re-run).

## 4. Error taxonomy (share of the problems of each subset, %)

**math/arithmetic** (n=200)

| category | baseline SFT | our SFT (s15) | + RL (r2) | final (d14 base) |
|---|---|---|---|---|
| correct | 1.5 | 12.0 | 27.0 | 37.0 |
| near miss (<=10%) | 1.0 | 4.5 | 2.0 | 3.0 |
| off by 10^k | 0.0 | 0.0 | 0.0 | 0.0 |
| copied a number from the question | 55.5 | 28.5 | 27.5 | 24.5 |
| degenerate / looping | 0.5 | 1.0 | 10.0 | 6.0 |
| no answer | 0.0 | 0.5 | 1.0 | 1.5 |
| other wrong answer | 41.5 | 53.5 | 32.5 | 28.0 |

**math/gsm8k_easy** (n=147)

| category | baseline SFT | our SFT (s15) | + RL (r2) | final (d14 base) |
|---|---|---|---|---|
| correct | 3.4 | 11.6 | 10.9 | 14.3 |
| near miss (<=10%) | 2.0 | 2.7 | 3.4 | 2.0 |
| off by 10^k | 2.0 | 2.7 | 2.0 | 2.0 |
| copied a number from the question | 17.7 | 11.6 | 25.2 | 26.5 |
| degenerate / looping | 4.1 | 0.7 | 4.1 | 3.4 |
| no answer | 0.7 | 0.0 | 0.7 | 0.7 |
| other wrong answer | 70.1 | 70.7 | 53.7 | 51.0 |

**code/mbpp_easy** (n=91)

| category | baseline SFT | our SFT (s15) | + RL (r2) | final (d14 base) |
|---|---|---|---|---|
| correct | 0.0 | 1.1 | 0.0 | 0.0 |
| degenerate / looping | 8.8 | 6.6 | 61.5 | 15.4 |
| syntax error | 27.5 | 49.5 | 26.4 | 57.1 |
| missing entry point | 1.1 | 0.0 | 0.0 | 0.0 |
| runs but fails tests | 62.6 | 42.9 | 9.9 | 26.4 |
| empty | 0.0 | 0.0 | 2.2 | 1.1 |

**code/python_math** (n=200)

| category | baseline SFT | our SFT (s15) | + RL (r2) | final (d14 base) |
|---|---|---|---|---|
| correct | 24.5 | 64.0 | 65.0 | 49.0 |
| degenerate / looping | 8.5 | 0.5 | 0.0 | 8.5 |
| syntax error | 4.0 | 0.0 | 0.0 | 7.0 |
| missing entry point | 0.0 | 0.0 | 0.0 | 0.0 |
| runs but fails tests | 63.0 | 35.5 | 35.0 | 35.5 |
| empty | 0.0 | 0.0 | 0.0 | 0.0 |

Categories are exclusive and checked in this order. Math: near miss = within 10% of the reference;
off by 10^k = right digits, wrong magnitude; copied = the answer is a number of the question;
degenerate = repeated text or an answer with more than 15 digits. Code: degenerate = repeated lines or
text; syntax error = does not parse; missing entry point = the required function is not defined;
runs but fails tests = parses and defines the function, but a test fails (wrong logic or runtime error).
The official solver keeps only the final answer of math problems that produced one, so the math categories
use that answer (and the full text when there is no answer).

| code subset: % of programs containing the calculator tool token python_start | baseline SFT | our SFT (s15) | + RL (r2) | final (d14 base) |
|---|---|---|---|---|
| code/mbpp_easy | 0.0 | 0.0 | 26.4 | 7.7 |
| code/python_math | 0.0 | 0.0 | 0.0 | 7.0 |

### What changed between stages (number of problems)

| subset | baseline SFT -> our SFT (s15): fixed / broken | our SFT (s15) -> + RL (r2): fixed / broken | + RL (r2) -> final (d14 base): fixed / broken |
|---|---|---|---|
| math/arithmetic | 23 / 2 | 48 / 18 | 49 / 29 |
| math/gsm8k_easy | 17 / 5 | 12 / 13 | 14 / 9 |
| code/mbpp_easy | 1 / 0 | 0 / 1 | 0 / 0 |
| code/python_math | 94 / 15 | 19 / 17 | 17 / 49 |

