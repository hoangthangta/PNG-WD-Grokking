"""Steps to the threshold for every method on the four tasks: median (dot), range over the seeds
that reach the threshold (line), single seeds (small dots) and seeds that fail (right).
Usage: python scripts/paper/fig_results.py runs figs"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from grokbench import results as R  # noqa: E402

ROOT, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "pdf.fonttype": 42})
TEXT, MUTED, GRID = "#191919", "#666666", "#e8e8e8"
FAMILY = {"base": ("Baseline", "#8a8a8a"), "wd": ("Weight decay schedule", "#257de0"),
          "grad": ("Gradient filter / projection", "#f47230"), "norm": ("Norm constraint", "#00b894"),
          "ours": ("PNG-WD (ours)", "#ec4647")}
METHODS = [("Baseline", "baseline", "base"), ("AdamW, WD", "wd_only", "wd"),
           ("CvAdamW (kappa)", "cvadamw", "wd"), ("CvAdamW (z-score)", "cvadamw_z", "wd"),
           ("Critical Windows", "CW", "wd"), ("Grokfast-MA", "grokfast_ma", "grad"),
           ("Grokfast-EMA", "grokfast_ema", "grad"), ("⊥Grad", "orthograd", "grad"),
           ("Constrained norm", "normproj", "norm"), ("CPR (Kappa-WS)", "cpr", "norm"),
           ("CPR (std-init bound)", "cpr_std", "norm"), ("Standard init (oracle)", "std_init", "base"),
           ("PNG-WD (ours)", "png_wd", "ours")]
TASKS = [("modmul_mul", "transformer", {}, "cw_s100_l2000", "ModMul", "val acc ≥ 95%"),
         ("parity", "mlp", {}, "cw_paper", "Sparse parity", "val acc ≥ 95%"),
         ("mnist", "mlp", {"rel": 0.95, "rel_ref": "mlp_baseline"}, "cw_s1000_l10000", "MNIST (init ×8)", "val acc ≥ 84.4%"),
         ("qm9", "nnconv", {"le": 1.0}, "cw_paper", "QM9 (init ×3)", "val loss ≤ 1.0")]
BUDGET, FAILX = 50000, 1.4e5


def fmt(v):
    return f"{v:,.0f}"

fig, axes = plt.subplots(1, 4, figsize=(8.6, 6.6), sharey=True)
ys = np.arange(len(METHODS))[::-1]
for ax, (folder, arch, thr_args, cw, title, thr_txt) in zip(axes, TASKS):
    groups = R.load_groups([os.path.join(ROOT, folder)])
    thr = R.resolve_threshold(groups, **thr_args)
    for y in ys[::2]:
        ax.axhspan(y - 0.5, y + 0.5, color="#f7f7f7", lw=0, zorder=0)
    ax.axvline(BUDGET, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    meds = {}
    for y, (name, m, fam) in zip(ys, METHODS):
        g = f"{arch}_{cw if m == 'CW' else m}"
        if g not in groups:
            continue
        col = FAMILY[fam][1]
        rs = R.runs_at(groups[g], thr)
        hit = np.array(sorted(r["steps"] for r in rs if r["steps"] is not None), float)
        n_fail = len(rs) - len(hit)
        if len(hit):
            ax.plot([hit.min(), hit.max()], [y, y], color=col, lw=1.2, alpha=0.6, zorder=2, solid_capstyle="round")
            ax.scatter(hit, np.full(len(hit), y), s=5, color=col, alpha=0.45, lw=0, zorder=3)
        med = np.median(R.censored(rs))
        meds[fam if fam == "ours" else name] = (med, y, col)
        if med < BUDGET:
            ax.scatter([med], [y], s=55 if fam == "ours" else 40, color=col, edgecolor="white", lw=0.8, zorder=4)
        if n_fail:
            ax.text(FAILX, y, f"{n_fail}/{len(rs)}", va="center", ha="left", fontsize=12, color=MUTED)
    # label the median of PNG-WD and of the fastest other method
    best = min((v for k, v in meds.items() if k != "ours"), key=lambda v: v[0])
    for (med, y, col), bold in ((meds["ours"], True), (best, False)):
        if med < BUDGET:
            ax.text(med, y + 0.22, fmt(med), ha="center", va="bottom", fontsize=12, color=col,
                    fontweight="bold" if bold else "normal", zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(12, 3.2e5)
    ax.set_xticks([1e2, 1e3, 1e4])
    ax.set_ylim(-0.5, len(METHODS) - 0.5)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_title(f"{title}\n", fontsize=14, color=TEXT, pad=4)
    ax.text(0.4, 1.005, thr_txt, transform=ax.transAxes, ha="center", va="bottom", fontsize=12, color=MUTED)
    ax.text(FAILX, len(METHODS) - 0.55, "fail", ha="left", va="bottom", fontsize=12, color=MUTED)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(ys)
axes[0].set_yticklabels([n for n, _, _ in METHODS])
for lab, (_, _, fam) in zip(axes[0].get_yticklabels(), METHODS):
    if fam == "ours":
        lab.set_fontweight("bold")
handles = [Line2D([], [], marker="o", ls="", color=c, markeredgecolor="white", markersize=7, label=l)
           for l, c in FAMILY.values()]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.52, 1.13),
           handletextpad=0.1, columnspacing=0.8)
fig.subplots_adjust(wspace=0.36)
# group labels: standard vs enlarged initialization
for i, lab in ((0, "Standard initialization"), (2, "Enlarged initialization")):
    l, r = axes[i].get_position().x0, axes[i + 1].get_position().x1
    y = axes[i].get_position().y1 + 0.085
    fig.text((l + r) / 2, y + 0.008, lab, ha="center", va="bottom", fontsize=13, color=TEXT, fontweight="bold")
    fig.add_artist(Line2D([l, r], [y, y], color=MUTED, lw=0.8))
fig.supxlabel("steps to threshold (log scale)", x=0.55, y=0.02, fontsize=12, color=TEXT)
fig.savefig(os.path.join(OUT, "fig_results.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_results.png"), dpi=200, bbox_inches="tight")
print("saved")
