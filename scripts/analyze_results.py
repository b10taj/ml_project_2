"""
Statistical and error analysis of saved evaluation results (CPU only, no model needed).

Reads the per-problem records that scripts/evaluate.py writes (results/**/<run>.jsonl) and the validation suite
(data/val), and produces:
  1. every run's score S with a 95% bootstrap confidence interval (resampling problems within each subset),
  2. paired comparisons between runs (same problems, paired bootstrap of the score difference),
  3. the training noise measured from replicate runs (same recipe, different runs),
  4. an error taxonomy per subset (why problems fail) and what changed between stages (fixed / broken problems),
  5. a figure of the error taxonomy (docs/figures/error_taxonomy.png).

    python -m scripts.analyze_results                      # default analysis, writes results/analysis/analysis.md
    python -m scripts.analyze_results --compare sweep/d12_baseline_s15_tgxl_half rl/d12_baseline_s15_tgxl_half_r2_math

A run is named by its path under results/ without extension. "a+b" averages replicate runs a and b per problem.
"""

import os
import re
import ast
import glob
import json
import argparse
import warnings

import numpy as np

from tasks.eval_suite import load_suite, parse_number, NUMBER_RE

SUBSETS = ["math/arithmetic", "math/gsm8k_easy", "code/mbpp_easy", "code/python_math"]

SFT_REF = "outputs/sft_d12_baseline_s0_ref"
S7 = "sweep/d12_baseline_s7_nochat_long"
S15 = "sweep/d12_baseline_s15_tgxl_half"
S16 = "sweep/d12_baseline_s16_tgxl_full"
RL = "rl/d12_baseline_s15_tgxl_half_"
ABL = lambda name: f"abl/{name}_sft1+abl/{name}_sft2"

DEFAULT_COMPARISONS = [
    (SFT_REF, S7, "SFT: drop smoltalk (equal FLOPs)"),
    (SFT_REF, S15, "SFT: baseline recipe -> best recipe s15"),
    (S15, S16, "SFT: 2x TinyGSM (s15 -> s16)"),
    (S15, RL + "r2_math", "RL: 2e7 math tokens on s15"),
    (RL + "r1_both", RL + "r2_math", "RL: math+code -> math only"),
    (RL + "r5_math1e7", RL + "r2_math", "RL dose: 1e7 -> 2e7"),
    (RL + "r2_math", RL + "r3_math4e7", "RL dose: 2e7 -> 4e7"),
    (RL + "r3_math4e7", RL + "r4_math8e7", "RL dose: 4e7 -> 8e7"),
    (RL + "r2_math", RL + "r6_math2e7b", "RL replicate (same recipe)"),
    ("final/d12_dryrun_sft", "final/d12_dryrun_rl", "Final pipeline dry run: SFT -> RL"),
    ("final/d14_final_sft", "final/d14_final_rl", "Final run (d14, full budget): SFT -> RL"),
    (S15, "final/d14_final_sft", "Final base (d14, web_heavy, 0.92 B) vs d12 fineweb 1/3 B, same SFT s15"),
    ("final/d12_dryrun_rl", "final/d14_final_rl", "Final run vs dry run (d12 base, same SFT+RL)"),
    (RL + "r2_math", "final/d14_final_rl", "Final run vs best ablation r2 (d12 base)"),
    (ABL("d12_baseline"), ABL("d12_web_heavy"), "Pretraining mix: fineweb -> web_heavy (d12)"),
    (ABL("d10_web_heavy"), ABL("d12_web_heavy"), "Size: d10 -> d12 (web_heavy, 1/3 B)"),
    (ABL("d12_web_heavy"), ABL("d14_web_heavy"), "Size: d12 -> d14 (web_heavy, 1/3 B)"),
    (ABL("d14_web_heavy"), ABL("d16_web_heavy"), "Size: d14 -> d16 (web_heavy, 1/3 B)"),
    (ABL("d12_baseline"), "abl_check/d12_baseline_sft1+abl_check/d12_baseline_sft2", "Control: d12_baseline re-run"),
    # Seed replicates: same pretraining recipe and SFT, pretraining seed 43/44 instead of 42 (Ilias's runs).
    # abl_check is a 4th fineweb base: our own pretraining run of the same recipe, fine-tuned with Ilias's script.
    (ABL("d12_baseline") + "+" + ABL("d12_baseline_s43") + "+" + ABL("d12_baseline_s44"),
     ABL("d12_web_heavy") + "+" + ABL("d12_web_heavy_s43") + "+" + ABL("d12_web_heavy_s44"),
     "Pretraining mix: fineweb -> web_heavy (d12, seeds 42+43+44)"),
    (ABL("d12_web_heavy") + "+" + ABL("d12_web_heavy_s43") + "+" + ABL("d12_web_heavy_s44"), ABL("d12_final_web_heavy_full"),
     "Pretraining budget: 1/3 B (3 seeds) -> 0.92 B (_xl data), d12 web_heavy"),
]
SEED_GROUPS = {
    "d12 fineweb (Ilias seeds 42, 43, 44; our run)": [ABL("d12_baseline"), ABL("d12_baseline_s43"), ABL("d12_baseline_s44"),
                                                      "abl_check/d12_baseline_sft1+abl_check/d12_baseline_sft2"],
    "d12 web_heavy (seeds 42, 43, 44)": [ABL("d12_web_heavy"), ABL("d12_web_heavy_s43"), ABL("d12_web_heavy_s44")],
}
DEFAULT_PIPELINE = [(SFT_REF, "baseline SFT"), (S15, "our SFT (s15)"), (RL + "r2_math", "+ RL (r2)"),
                    ("final/d14_final_rl", "final (d14 base)")]

MATH_CATEGORIES = ["correct", "near miss (<=10%)", "off by 10^k", "copied a number from the question",
                   "degenerate / looping", "no answer", "other wrong answer"]
CODE_CATEGORIES = ["correct", "degenerate / looping", "syntax error", "missing entry point",
                   "runs but fails tests", "empty"]

# -----------------------------------------------------------------------------
# Loading


def load_run(results_dir, spec):
    """Returns {id: record} with record['correct'] averaged over the replicates of `spec` ('a+b')."""
    runs = []
    for name in spec.split("+"):
        path = os.path.join(results_dir, name + ".jsonl")
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            runs.append({r["id"]: r for r in map(json.loads, f) if r})
    ids = set(runs[0])
    if any(set(r) != ids for r in runs):
        raise ValueError(f"{spec}: replicates were not evaluated on the same problems")
    merged = {}
    for i in ids:
        rec = dict(runs[0][i])
        rec["correct"] = float(np.mean([float(r[i]["correct"]) for r in runs]))
        merged[i] = rec
    return merged


def to_arrays(run, ids_by_subset):
    return {s: np.array([run[i]["correct"] for i in ids], dtype=float) for s, ids in ids_by_subset.items()}


def score(subset_means):
    """S in points: 0.5 * mean(math subsets) + 0.5 * mean(code subsets) = mean over the 4 subsets."""
    return 100.0 * np.mean([subset_means[s] for s in SUBSETS], axis=0)

# -----------------------------------------------------------------------------
# Statistics


def bootstrap_indices(ids_by_subset, n_boot, seed):
    rng = np.random.default_rng(seed)
    return {s: rng.integers(0, len(ids), size=(n_boot, len(ids))) for s, ids in ids_by_subset.items()}


def bootstrap_scores(arrays, idx):
    return score({s: arrays[s][idx[s]].mean(axis=1) for s in SUBSETS})


def ci(samples, level=0.95):
    lo, hi = np.percentile(samples, [50 * (1 - level), 50 * (1 + level)])
    return lo, hi

# -----------------------------------------------------------------------------
# Error taxonomy


def is_degenerate(text):
    # a unit (starting with a non-space, so indentation does not count) repeated 9+ times over 40+ characters
    if any(len(m.group(0)) >= 40 for m in re.finditer(r"(\S.{0,39}?)\1{8,}", text, flags=re.DOTALL)):
        return True
    if re.search(r"[ \t]{40,}", text):
        return True
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) >= 8:
        top = max(lines.count(l) for l in set(lines))
        if top >= 5 and top / len(lines) >= 0.3:
            return True
    return False


def question_numbers(question):
    out = []
    for n in NUMBER_RE.findall(question):
        v = parse_number(n)
        if v is not None:
            out.append(v)
    return out


def classify_math(item, rec):
    if rec["correct"]:
        return "correct"
    pred = rec.get("extracted")
    if len(re.sub(r"\D", "", str(pred or ""))) > 15 or is_degenerate(rec.get("output") or ""):
        return "degenerate / looping"
    if pred is None or not str(pred).strip():
        return "no answer"
    p, r = parse_number(pred), parse_number(item["answer"])
    if p is None or r is None:
        return "no answer"
    if any(abs(p - q) <= 1e-9 * max(1.0, abs(q)) for q in question_numbers(item["question"])):
        return "copied a number from the question"
    if abs(p - r) <= 0.1 * max(1.0, abs(r)):
        return "near miss (<=10%)"
    if p != 0 and r != 0:
        k = np.log10(abs(p / r))
        if abs(k - round(k)) < 1e-6 and round(k) != 0:
            return "off by 10^k"
    return "other wrong answer"


def classify_code(item, rec):
    if rec["correct"]:
        return "correct"
    code = rec.get("extracted") or ""
    if not code.strip():
        return "empty"
    if is_degenerate(code):
        return "degenerate / looping"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return "syntax error"
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if item.get("entry_point") and item["entry_point"] not in defined:
        return "missing entry point"
    return "runs but fails tests"


def taxonomy(items_by_id, run):
    """Returns {subset: {category: count}} (replicate-averaged runs are not supported here)."""
    out = {s: {} for s in SUBSETS}
    for i, rec in run.items():
        item = items_by_id[i]
        s = f"{item['family']}/{item['subset']}"
        cat = classify_math(item, rec) if item["family"] == "math" else classify_code(item, rec)
        out[s][cat] = out[s].get(cat, 0) + 1
    return out

# -----------------------------------------------------------------------------
# Report


def fmt_ci(x, lo, hi):
    return f"{x:5.2f} [{lo:5.2f}, {hi:5.2f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=str, default="results")
    parser.add_argument("--suite", type=str, default="data/val")
    parser.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"), help="extra paired comparison")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results/analysis/analysis.md")
    parser.add_argument("--figure", type=str, default="docs/figures/error_taxonomy.png")
    args = parser.parse_args()

    items = load_suite(args.suite)
    items_by_id = {it["id"]: it for it in items}
    ids_by_subset = {s: sorted(it["id"] for it in items if f"{it['family']}/{it['subset']}" == s) for s in SUBSETS}
    idx = bootstrap_indices(ids_by_subset, args.n_boot, args.seed)
    lines = []
    emit = lambda s="": (print(s), lines.append(s))

    cache = {}
    def get(spec):
        if spec not in cache:
            run = load_run(args.results, spec)
            if run is not None and set(run) != set(items_by_id):
                raise ValueError(f"{spec}: evaluated on different problems than {args.suite}")
            cache[spec] = run
        return cache[spec]

    # 1. every run, with a 95% CI
    names = sorted(os.path.relpath(p, args.results)[:-len(".jsonl")].replace(os.sep, "/")
                   for p in glob.glob(os.path.join(args.results, "**", "*.jsonl"), recursive=True))
    emit("# Statistical and error analysis of the validation results")
    emit()
    emit(f"Validation suite: {len(items)} problems ({', '.join(f'{s} n={len(v)}' for s, v in ids_by_subset.items())}).")
    emit(f"95% CIs: bootstrap over problems ({args.n_boot} resamples, stratified by subset). They measure the")
    emit("uncertainty from the finite problem set (what changes on a new set of problems such as the hidden test set),")
    emit("not the training noise, which section 3 measures separately.")
    emit()
    emit("## 1. Scores with 95% confidence intervals")
    emit()
    emit("| run | S [95% CI] | SE | " + " | ".join(s.split("/")[1] for s in SUBSETS) + " |")
    emit("|---|---|---|" + "---|" * len(SUBSETS))
    single_se = []
    for name in names:
        arr = to_arrays(get(name), ids_by_subset)
        s0 = score({s: arr[s].mean() for s in SUBSETS})
        boot = bootstrap_scores(arr, idx)
        single_se.append(boot.std())
        emit(f"| {name} | {fmt_ci(s0, *ci(boot))} | {boot.std():.2f} | "
             + " | ".join(f"{100 * arr[s].mean():.1f}" for s in SUBSETS) + " |")
    emit()

    # 3 (computed first, used in 2). training noise from replicates
    pairs = []
    for name in names:
        if name.endswith("_sft1") and name[:-1] + "2" in names:
            pairs.append((name, name[:-1] + "2"))
    if RL + "r2_math" in names and RL + "r6_math2e7b" in names:
        pairs.append((RL + "r2_math", RL + "r6_math2e7b"))
    deltas = []
    for a, b in pairs:
        sa = score({s: v.mean() for s, v in to_arrays(get(a), ids_by_subset).items()})
        sb = score({s: v.mean() for s, v in to_arrays(get(b), ids_by_subset).items()})
        deltas.append(sb - sa)
    deltas = np.array(deltas)
    sigma_train = float(np.sqrt(np.mean(deltas ** 2) / 2)) if len(deltas) else float("nan")

    # 2. paired comparisons
    comparisons = DEFAULT_COMPARISONS + [(a, b, "user comparison") for a, b in (args.compare or [])]
    emit("## 2. Paired comparisons (B minus A, same problems)")
    emit()
    emit("Delta CI: paired bootstrap (the same resampled problems for both runs). *Significant* = the CI excludes 0")
    emit(f"**and** |Delta| > 2 x sqrt(2) x sigma_train = {2 * np.sqrt(2) * sigma_train:.2f} points (training noise of")
    emit("a difference of two runs, section 3). Runs written `a+b` are the mean of 2 replicates (their training noise")
    emit("is smaller by sqrt(2), so the test is conservative for them).")
    emit()
    emit("| comparison | A | B | Delta S [95% CI] | fixed / broken | significant |")
    emit("|---|---|---|---|---|---|")
    for a, b, label in comparisons:
        ra, rb = get(a), get(b)
        if ra is None or rb is None:
            emit(f"| {label} | missing: {a if ra is None else b} | | | | |")
            continue
        xa, xb = to_arrays(ra, ids_by_subset), to_arrays(rb, ids_by_subset)
        sa, sb = score({s: xa[s].mean() for s in SUBSETS}), score({s: xb[s].mean() for s in SUBSETS})
        d = bootstrap_scores(xb, idx) - bootstrap_scores(xa, idx)
        lo, hi = ci(d)
        fixed = sum(int(rb[i]["correct"] > ra[i]["correct"]) for i in ra)
        broken = sum(int(rb[i]["correct"] < ra[i]["correct"]) for i in ra)
        sig = "yes" if (lo > 0 or hi < 0) and abs(sb - sa) > 2 * np.sqrt(2) * sigma_train else "no"
        emit(f"| {label} | {sa:.2f} | {sb:.2f} | {fmt_ci(sb - sa, lo, hi)} | {fixed} / {broken} | {sig} |")
    emit()

    emit("## 3. Training noise (same recipe, two runs)")
    emit()
    emit("| replicate pair | Delta S |")
    emit("|---|---|")
    for (a, b), d in zip(pairs, deltas):
        emit(f"| {a} vs {b.split('/')[-1]} | {d:+.2f} |")
    emit()
    emit(f"sigma_train (std of one run, sqrt(mean(Delta^2) / 2) over {len(deltas)} pairs) = **{sigma_train:.2f} points**.")
    emit(f"Problem-sampling SE of one run (median over runs, section 1) = **{np.median(single_se):.2f} points**.")
    emit()

    emit("### Pretraining-seed noise (same pretraining recipe, different seeds; each base = mean of its 2 SFT runs)")
    emit()
    emit("| recipe | S per seed | mean | std |")
    emit("|---|---|---|---|")
    ss, dof = 0.0, 0
    for label, specs in SEED_GROUPS.items():
        vals = [score({s: v.mean() for s, v in to_arrays(get(sp), ids_by_subset).items()})
                for sp in specs if get(sp) is not None]
        if len(vals) < 2:
            continue
        vals = np.array(vals)
        ss += ((vals - vals.mean()) ** 2).sum()
        dof += len(vals) - 1
        emit(f"| {label} | {', '.join(f'{v:.2f}' for v in vals)} | {vals.mean():.2f} | {vals.std(ddof=1):.2f} |")
    emit()
    if dof:
        sigma_base = float(np.sqrt(ss / dof))
        sigma_seed = float(np.sqrt(max(sigma_base ** 2 - sigma_train ** 2 / 2, 0.0)))
        emit(f"Pooled std of one base (2 SFT runs averaged) = **{sigma_base:.2f} points** ({dof} degrees of freedom);")
        emit(f"removing the SFT noise (sigma_train^2 / 2) leaves a pretraining-seed std of **{sigma_seed:.2f} points**.")
        emit(f"A difference of two single-seed bases is significant only above 2 x sqrt(2) x {sigma_base:.2f} = "
             f"{2 * np.sqrt(2) * sigma_base:.2f} points. The *significant* column of section 2 only accounts for the "
             "SFT noise, so it overstates comparisons between different pretraining runs (mix, size, control re-run).")
        emit()

    # 4. error taxonomy
    emit("## 4. Error taxonomy (share of the problems of each subset, %)")
    emit()
    pipeline = [(spec, label) for spec, label in DEFAULT_PIPELINE if get(spec) is not None]
    tax = {spec: taxonomy(items_by_id, get(spec)) for spec, _ in pipeline}
    for s in SUBSETS:
        cats = MATH_CATEGORIES if s.startswith("math") else CODE_CATEGORIES
        n = len(ids_by_subset[s])
        emit(f"**{s}** (n={n})")
        emit()
        emit("| category | " + " | ".join(label for _, label in pipeline) + " |")
        emit("|---|" + "---|" * len(pipeline))
        for c in cats:
            emit(f"| {c} | " + " | ".join(f"{100 * tax[spec][s].get(c, 0) / n:.1f}" for spec, _ in pipeline) + " |")
        emit()
    emit("Categories are exclusive and checked in this order. Math: near miss = within 10% of the reference;")
    emit("off by 10^k = right digits, wrong magnitude; copied = the answer is a number of the question;")
    emit("degenerate = repeated text or an answer with more than 15 digits. Code: degenerate = repeated lines or")
    emit("text; syntax error = does not parse; missing entry point = the required function is not defined;")
    emit("runs but fails tests = parses and defines the function, but a test fails (wrong logic or runtime error).")
    emit("The official solver keeps only the final answer of math problems that produced one, so the math categories")
    emit("use that answer (and the full text when there is no answer).")
    emit()
    emit("| code subset: % of programs containing the calculator tool token python_start | "
         + " | ".join(label for _, label in pipeline) + " |")
    emit("|---|" + "---|" * len(pipeline))
    for s in SUBSETS[2:]:
        cells = []
        for spec, _ in pipeline:
            run = get(spec)
            cells.append(f"{100 * np.mean(['<|python_start|>' in (run[i].get('output') or '') for i in ids_by_subset[s]]):.1f}")
        emit(f"| {s} | " + " | ".join(cells) + " |")
    emit()

    # transitions between consecutive stages
    emit("### What changed between stages (number of problems)")
    emit()
    emit("| subset | " + " | ".join(f"{la} -> {lb}: fixed / broken" for (_, la), (_, lb) in zip(pipeline, pipeline[1:])) + " |")
    emit("|---|" + "---|" * (len(pipeline) - 1))
    for s in SUBSETS:
        cells = []
        for (a, _), (b, _) in zip(pipeline, pipeline[1:]):
            ra, rb = get(a), get(b)
            fixed = sum(1 for i in ids_by_subset[s] if rb[i]["correct"] and not ra[i]["correct"])
            broken = sum(1 for i in ids_by_subset[s] if ra[i]["correct"] and not rb[i]["correct"])
            cells.append(f"{fixed} / {broken}")
        emit(f"| {s} | " + " | ".join(cells) + " |")
    emit()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {args.out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no figure")
        return
    colors = {"correct": "#2ca02c", "near miss (<=10%)": "#98df8a", "off by 10^k": "#ffbb78",
              "copied a number from the question": "#ff7f0e", "degenerate / looping": "#d62728",
              "no answer": "#7f7f7f", "empty": "#7f7f7f", "other wrong answer": "#aec7e8",
              "runs but fails tests": "#1f77b4", "syntax error": "#9467bd", "missing entry point": "#c5b0d5"}
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True)
    handles = {}
    for ax, s in zip(axes, SUBSETS):
        cats = MATH_CATEGORIES if s.startswith("math") else CODE_CATEGORIES
        n = len(ids_by_subset[s])
        bottom = np.zeros(len(pipeline))
        for c in cats:
            vals = np.array([100 * tax[spec][s].get(c, 0) / n for spec, _ in pipeline])
            handles[c] = ax.bar(range(len(pipeline)), vals, bottom=bottom, width=0.7, color=colors[c],
                                edgecolor="white", linewidth=0.5)
            bottom += vals
        ax.set_xticks(range(len(pipeline)))
        ax.set_xticklabels([label for _, label in pipeline], rotation=25, ha="right", fontsize=9)
        ax.set_title(s, fontsize=10)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("% of problems")
    fig.legend([handles[c] for c in handles], list(handles), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.36, wspace=0.08)
    os.makedirs(os.path.dirname(args.figure), exist_ok=True)
    fig.savefig(args.figure, dpi=150, bbox_inches="tight")
    print(f"Wrote {args.figure}")


if __name__ == "__main__":
    main()
