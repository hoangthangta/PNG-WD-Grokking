"""Steps to the threshold per seed for every method on the four tasks (one figure for the
comparison tables). Usage: python scripts/paper/fig_results.py runs figs"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from grokbench import results as R  # noqa: E402

ROOT, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
GRAY, DARK, RED = "#8a8a8a", "#444444", "#ec4647"

METHODS = [("Baseline", "baseline"), ("AdamW, WD", "wd_only"), ("Grokfast-MA", "grokfast_ma"),
           ("Grokfast-EMA", "grokfast_ema"), ("⊥Grad", "orthograd"), ("CvAdamW (kappa)", "cvadamw"),
           ("CvAdamW (z-score)", "cvadamw_z"), ("Critical Windows", "CW"), ("Constrained norm", "normproj"),
           ("CPR (Kappa-WS)", "cpr"), ("CPR (std-init bound)", "cpr_std"), ("Standard init (oracle)", "std_init"),
           ("PNG-WD (ours)", "png_wd")]
# folder, arch, threshold, best Critical Windows placement, title, extra metric
TASKS = [("modmul_mul", "transformer", {}, "cw_s100_l2000", "ModMul", None),
         ("mnist", "mlp", {"rel": 0.95, "rel_ref": "mlp_baseline"}, "cw_s1000_l10000", "MNIST (init ×8)", "acc"),
         ("qm9", "nnconv", {"le": 1.0}, "cw_paper", "QM9 (init ×3)", "loss"),
         ("parity", "mlp", {}, "cw_paper", "Sparse parity", None)]

fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.3), sharey=True)
ys = np.arange(len(METHODS))[::-1]
for ax, (folder, arch, thr_args, cw, title, extra) in zip(axes, TASKS):
    groups = R.load_groups([os.path.join(ROOT, folder)])
    thr = R.resolve_threshold(groups, **thr_args)
    budget = 50000
    ax.axvspan(budget, 2.5e5, color="#f2f2f2", lw=0, zorder=0)
    for y, (name, m) in zip(ys, METHODS):
        g = f"{arch}_{cw if m == 'CW' else m}"
        if g not in groups:
            ax.text(70, y, "--", va="center", color=GRAY, fontsize=7)
            continue
        rs = R.runs_at(groups[g], thr)
        col = RED if m == "png_wd" else DARK
        hit = np.array([r["steps"] for r in rs if r["steps"] is not None], float)
        n_fail = len(rs) - len(hit)
        jit = np.linspace(-0.22, 0.22, max(len(rs), 2))[:len(hit)]
        ax.scatter(hit, y + jit, s=7, color=col, alpha=0.75, lw=0, zorder=3)
        if n_fail:
            ax.scatter([1.2e5], [y], marker="x", s=12, color=GRAY, lw=0.9, zorder=3)
            ax.text(1.55e5, y, str(n_fail), va="center", fontsize=6, color=GRAY)
        med = np.median(R.censored(rs))
        if med < budget:
            ax.plot([med, med], [y - 0.35, y + 0.35], color=col, lw=1.6, zorder=4)
        if extra:
            v = np.mean([r["final_acc"] if extra == "acc" else r["min_loss"] for r in rs])
            ax.annotate(f"{v:.1f}" if extra == "acc" else (f"{v:.2f}" if v < 100 else f"{v:.0f}"),
                        xy=(1.07, y), xycoords=("axes fraction", "data"), va="center", ha="left",
                        fontsize=6.5, color=col, annotation_clip=False)
    if extra:
        ax.annotate("final\nacc (%)" if extra == "acc" else "min\nloss", xy=(1.07, ys[0] + 0.75),
                    xycoords=("axes fraction", "data"), ha="left", va="bottom", fontsize=6.5, color=DARK,
                    annotation_clip=False)
    ax.set_xscale("log")
    ax.set_xlim(15, 2.5e5)
    ax.set_xticks([1e2, 1e3, 1e4])
    ax.set_ylim(-0.7, len(METHODS) - 0.3)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("steps to threshold")
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(ys)
axes[0].set_yticklabels([n for n, _ in METHODS])
for lab in axes[0].get_yticklabels():
    if lab.get_text().startswith("PNG"):
        lab.set_color(RED); lab.set_fontweight("bold")
fig.subplots_adjust(wspace=0.5)
fig.savefig(os.path.join(OUT, "fig_results.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_results.png"), dpi=200, bbox_inches="tight")
print("saved")
