# Pretraining hand-off (Ilias -> Badis), Dec 11, 2026; status updated Dec 13

**Update Dec 13:** configuration B (d14, `final_web_heavy`, `team_v2`) was run by the team as the final run (job 5280775,
96.9% of B, validation score 25.54). The seed replicates and the full-budget d12 run were also done. Result: d14 beats d12 by
0.009 bpb at the full budget (the prediction held), but **the 60/20/20 mixture shows no measurable score gain over fineweb only
once seeds are replicated** (3-seed means 21.23 vs 20.69, standard error 2.3). The "Evidence" column for the mixture below
describes the single-seed result at the time of writing; see section 7 of [experiments_report.md](experiments_report.md) for
the corrected statement. Sections 2A and 4 are kept for the record.

Status at Dec 11 (superseded): the pretraining experiments were finished with no GPU time left, so the planned seed replicates and the
full-budget runs (series C stage 2) were **not run**. Everything below rests on the measured runs of series B (data mix)
and series C stage 1 (model size at 1.02e18 FLOPs); the full-budget configuration is an extrapolation and is labelled as such.
Details, tables and caveats: [experiments_report.md](experiments_report.md). Figures: `docs/figures/`.

## 1. What was decided and why

| Choice | Decision | Evidence |
|---|---|---|
| Pretraining mixture | **fineweb .6 / finemath .2 / codeparrot .2** (`web_heavy`) | Best score of 11 mixes (24.81, control 23.28) and ahead of the fineweb-only control at all four depths (+4.75, +1.53, +0.37, +3.46). Not significant on its own (CI of d12 gap [-0.8, +4.0] from problem sampling only; pretraining noise unmeasured). Series B ranking among mixes is within noise, so this is the best-supported choice, not a proven one. |
| Depth at 1.02e18 FLOPs | **d12** | val bpb minimum at d12.4 (web_heavy) and d12.8 (control) by a parabola in log N; d12 also has the best score for both mixes. |
| Depth at the full budget (2.75e18) | **d14** (extrapolated) | Compute-optimal N scales as C^0.5, so 2.7x more compute moves the optimum from about 119M to about 190M parameters (d14 = 164M, d12 = 110M, d16 = 235M). With the stage-1 curvature, d14 is predicted about 0.010 bpb better than d12 (same size as the whole d10 to d16 spread at stage 1). d14 would train at 14.7 tokens per parameter, close to nanochat's tuned 12, while d12 would be at 32. **Not verified by a run.** |

## 2. Two configurations to choose from

### A. Tested configuration (fallback, no new pretraining compute needed beyond one rebuild)

| Item | Value |
|---|---|
| Data config | `configs/data/team_v1.json` (sources `fineweb`, `finemath`, `codeparrot`) |
| Mixture | `configs/mixtures/abl_web_heavy.json` |
| Depth / steps / tokens | d12, `--num-iterations=2520`, 1.32B tokens, batch 512 sequences |
| `base_train` command | `--depth=12 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/abl_web_heavy.json --num-iterations=2520 --device-batch-size=32` |
| C_pretrain | 1.022e18 (34.1% of B); C_total with the frozen SFT 1.079e18 (36.0%) |
| Measured | score 24.81 (SFT runs 23.42 and 26.20), min val bpb 0.9954, epochs fineweb/finemath/codeparrot = 1/1/1 |
| Existing checkpoint | `d12_web_heavy` (base) and `d12_web_heavy_sft1`, `_sft2` in `/scratch/itaj/nanochat` |

Uses only 36% of the budget. Safe and already evaluated.

### B. Full-budget configuration (recommended if the final run can be done; untested at this scale)

| Item | Value |
|---|---|
| Data config | `configs/data/team_v2.json` (adds `fineweb_xl` 8 shards, `finemath_xl` 16 shards, `codeparrot_xl` 10 shards; `fineweb` stays at 4 shards for the tokenizer) |
| Mixture | `configs/mixtures/final_web_heavy.json` (fineweb_xl .6, finemath_xl .2, codeparrot_xl .2) |
| Depth / steps / tokens | d14, `--num-iterations=4603`, 2.41B tokens, batch 512 sequences |
| `base_train` command | `--depth=14 --max-seq-len=1024 --window-pattern=L --mixture=configs/mixtures/final_web_heavy.json --num-iterations=4603 --device-batch-size=32` |
| C_pretrain | 2.75e18 (91.7% of B); about 110 min on 4 L40S |
| With frozen SFT | C_SFT = 8.3e16 (2.8% of B), C_total = 2.83e18 (94.4% of B) |
| With RL | 1e7 math + 1e7 code RL tokens cost about 1.35 x F x 2e7 = 3.1e16 (1.0%), so C_total about 95.4% of B, under the limit |
| Fallback | d12, `--num-iterations=6778` (3.55B tokens, 2.75e18), same mixture and data |
| Data size | see `results/data_report.txt`: fineweb_xl about 5.95B tokens, finemath_xl 1.95B, codeparrot_xl 1.13B. d14 needs about 1.45B / 0.48B / 0.48B (target tokens), so every source should stay near one epoch. |

If the final run's validation score is below the tested configuration A (24.81, mean of 2 SFTs), package A instead.
Because the score noise is about 3 to 5 points, compare with that in mind: only a clear drop (more than about 4 points)
should trigger the fallback. Use the saved `results/` of both and the val bpb.

## 3. What the experiment runner needs

- The data step must build, from scratch: the tokenizer source (`fineweb`, 4 shards), the pretraining sources of the
  chosen config, the SFT sources (`gsm8k`, `mbpp`, `tinygsm_big`; see Badis's SFT recipe) and the RL problems
  (`prepare_data --rl`). Config B downloads about 8 + 16 + 10 shards on top of the 4: allow hours and tens of GB.
- Use the same GPU count for pretraining and SFT (the SFT warm-starts its optimizer): `NPROC` handles it.
- Pretraining uses init seed 42 (`NANOCHAT_SEED` unset); do not set it in the runner.
- Frozen SFT used in all my runs: `--mixture="gsm8k:16,mbpp:32,tinygsm_big:1" --device-batch-size=32 --val-every=-1`.
- Check in the log: `Total training FLOPs estimate: 2.75e+18` (B) or `1.022e+18` (A), the `Data mixture` line, and the `epoch:` counters at the last step.

## 4. If no GPU is available for any rebuild

Package the existing checkpoint of configuration A: `make_submission --model sft:d12_web_heavy_sft2` (or `_sft1`), with an
experiment runner that rebuilds configuration A (it must be rerunnable by the graders from scratch). The choice
between the two SFT runs is a checkpoint selection on the validation suite, which the rules allow; report both scores.

## 5. Caveats to state in the report

- Pretraining noise was not measured by replicates; the seed-replicate scripts exist (`runs/abl/submit_replicates.sh`) but were not run.
- The d14 choice at the full budget is an extrapolation from a 4-point isoFLOP curve at one third of the budget.
- Weight decay is scaled by depth, not by the actual number of steps, so the long d12 or d14 runs use the value of the compute-optimal horizon.
- Arithmetic (25% of the score) is the noisiest subset and drives most of the differences between runs.
