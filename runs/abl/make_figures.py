"""Figures and tables of the pretraining ablations (series B: data mix, series C: model size) from results/abl/.

    python runs/abl/make_figures.py          # writes docs/figures/*.png and docs/figures/summary.csv

Needs numpy and matplotlib only (no GPU, no torch). Run from the repo root.
"""
import csv
import json
import math
import os
import re
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "docs/figures"
SUBS = ["code/mbpp_easy", "code/python_math", "math/arithmetic", "math/gsm8k_easy"]
# scaling parameters N = 12 n d^2 + V d (n layers, d = 64 n, V = 32768), as in the PDF
N_PARAMS = {n: 12 * n * (64 * n) ** 2 + 32768 * 64 * n for n in (10, 12, 14, 16)}
MIXES = {  # tag stem -> (label, web share)
    "baseline": ("fineweb only", 1.0), "web90": (".9/.05/.05", 0.9), "web80": (".8/.1/.1", 0.8),
    "web_heavy": (".6/.2/.2", 0.6), "fm30": (".7/.3/0", 0.7), "cp30": (".7/0/.3", 0.7),
    "balanced": (".4/.3/.3", 0.4), "mental": (".3/.4/.3", 0.3), "code_heavy": (".2/.2/.6", 0.2),
    "math_heavy": (".2/.6/.2", 0.2), "no_web": ("0/.5/.5", 0.0),
}


def pretrain_log(tag):
    p = f"results/abl/{tag}_pretrain.log"
    if not os.path.exists(p) and tag == "d12_baseline":
        p = "results/logs/slurm-nanochat-5209511.out"  # the control was trained by runs/baseline.sh
    return open(p, encoding="utf-8", errors="ignore").read() if os.path.exists(p) else None


def load(tag):
    sft = [json.load(open(f"results/abl/{tag}_sft{i}.json")) for i in (1, 2) if os.path.exists(f"results/abl/{tag}_sft{i}.json")]
    if not sft:
        return None
    log = pretrain_log(tag)
    bpb = re.search(r"Minimum validation bpb: ([\d.]+)", log).group(1) if log else None
    return dict(
        runs=[s["summary"]["final_score"] * 100 for s in sft],
        sub={k: st.mean(s["summary"]["subsets"][k]["accuracy"] * 100 for s in sft) for k in SUBS},
        bpb=float(bpb) if bpb else None,
    )


def main():
    os.makedirs(OUT, exist_ok=True)
    mix = {m: load(f"d12_{m}") for m in MIXES}
    mix = {m: v for m, v in mix.items() if v}
    size = {(m, d): load(f"d{d}_{m}") for m in ("baseline", "web_heavy") for d in (10, 12, 14, 16)}

    # summary table
    with open(f"{OUT}/summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "run1", "run2", "mean", "min_val_bpb"] + [s.split("/")[1] for s in SUBS])
        for m, v in mix.items():
            w.writerow([f"d12_{m}", *[f"{x:.2f}" for x in v["runs"]], f"{st.mean(v['runs']):.2f}", v["bpb"], *[f"{v['sub'][s]:.2f}" for s in SUBS]])
        for (m, d), v in size.items():
            if v and d != 12:
                w.writerow([f"d{d}_{m}", *[f"{x:.2f}" for x in v["runs"]], f"{st.mean(v['runs']):.2f}", v["bpb"], *[f"{v['sub'][s]:.2f}" for s in SUBS]])

    # Figure 1: iso-FLOP curve (min validation bpb vs parameters) with a parabola in log N and its extrapolation
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    colors = {"baseline": "tab:blue", "web_heavy": "tab:orange"}
    for m, label in (("baseline", "fineweb only"), ("web_heavy", "web_heavy .6/.2/.2")):
        ds = [d for d in (10, 12, 14, 16) if size[(m, d)]]
        x = np.array([math.log(N_PARAMS[d]) for d in ds])
        y = np.array([size[(m, d)]["bpb"] for d in ds])
        a, b, c = np.polyfit(x, y, 2)
        xs = np.linspace(x.min() - 0.1, x.max() + 0.1, 100)
        ax[0].plot(np.exp(xs) / 1e6, np.polyval([a, b, c], xs), "--", color=colors[m], alpha=0.6)
        ax[0].plot([N_PARAMS[d] / 1e6 for d in ds], y, "o", color=colors[m], label=label)
        for d in ds:
            ax[0].annotate(f"d{d}", (N_PARAMS[d] / 1e6, size[(m, d)]["bpb"]), textcoords="offset points", xytext=(4, 4), fontsize=7)
        # score
        sc = [st.mean(size[(m, d)]["runs"]) for d in ds]
        ax[1].errorbar([N_PARAMS[d] / 1e6 for d in ds], sc, yerr=[abs(size[(m, d)]["runs"][0] - size[(m, d)]["runs"][1]) / 2 for d in ds],
                       fmt="o-", color=colors[m], capsize=3, label=label)
    ax[0].set(xscale="log", xlabel="scaling parameters N (M)", ylabel="min validation bpb (own mixture)", title="Iso-FLOP, C = 1.02e18")
    ax[1].set(xscale="log", xlabel="scaling parameters N (M)", ylabel="validation score (mean of 2 SFTs)", title="Score at the same FLOPs")
    for a_ in ax:
        a_.legend(fontsize=8)
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/isoflop_size.png", dpi=160)
    plt.close(fig)

    # Figure 2: score of every mix (2 SFT runs as dots, mean as bar), sorted by web share
    order = sorted(mix, key=lambda m: -MIXES[m][1])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, m in enumerate(order):
        ax.bar(i, st.mean(mix[m]["runs"]), color="tab:blue" if m != "baseline" else "tab:gray", alpha=0.55)
        ax.plot([i, i], mix[m]["runs"], "ko", ms=3)
    ax.axhline(st.mean(mix["baseline"]["runs"]), color="tab:gray", ls="--", lw=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{MIXES[m][0]}\n(web {MIXES[m][1]:.1f})" for m in order], fontsize=7)
    ax.set(ylabel="validation score", title="Pretraining mix (fineweb/finemath/codeparrot), d12, 1.32B tokens; dots = 2 SFT runs")
    ax.set_ylim(15, 28)
    fig.tight_layout()
    fig.savefig(f"{OUT}/mix_scores.png", dpi=160)
    plt.close(fig)

    # Figure 3: subset differences to the control (shows the arithmetic vs gsm8k/python_math trade-off)
    names = [m for m in order if m != "baseline"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    width = 0.2
    for j, s in enumerate(SUBS):
        ax.bar(np.arange(len(names)) + (j - 1.5) * width, [mix[m]["sub"][s] - mix["baseline"]["sub"][s] for m in names], width, label=s.split("/")[1])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([MIXES[m][0] for m in names], fontsize=7)
    ax.set(ylabel="accuracy difference to fineweb only (points)", title="Per-subset effect of the pretraining mix (mean of 2 SFTs)")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(f"{OUT}/mix_subsets.png", dpi=160)
    plt.close(fig)
    print("wrote", OUT)


def replicates():
    """Figure 4: the three seeds (42, 43, 44) of the d12 control and of web_heavy, 2 SFT runs per base."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for j, (m, label, color) in enumerate((("baseline", "fineweb only", "tab:blue"), ("web_heavy", "web_heavy .6/.2/.2", "tab:orange"))):
        for k, sfx in enumerate(("", "_s43", "_s44")):
            sft = [json.load(open(f"results/abl/d12_{m}{sfx}_sft{i}.json"))["summary"]["final_score"] * 100 for i in (1, 2)]
            x = k + (j - 0.5) * 0.3
            ax.plot([x, x], sft, "o", color=color, label=label if k == 0 else None)
            ax.plot([x - 0.08, x + 0.08], [st.mean(sft)] * 2, "-", color=color, lw=2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["seed 42", "seed 43", "seed 44"])
    ax.set(ylabel="validation score (dots = 2 SFT runs, bar = mean)", title="Same recipe, different seed: base-to-base variation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/replicates.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
    replicates()
