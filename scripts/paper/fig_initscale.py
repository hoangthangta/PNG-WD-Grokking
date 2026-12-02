"""Paper figure "initscale": MNIST steps to threshold and final accuracy for init x1, x2, x4, x8.

    python scripts/paper/fig_initscale.py runs figs

Reads runs/init_x1/mnist, runs/init_x2/mnist, runs/init_x4/mnist (run_paper.py initscale) and the
main MNIST runs in runs/mnist for x8.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT, OUT = sys.argv[1:3]
INIT, X8 = ROOT, os.path.join(ROOT, "mnist")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "legend.frameon": False, "pdf.fonttype": 42})
STYLE = {"baseline": ("Baseline (WD 0.01)", "#8a8a8a", (0, (1, 1.5)), "o"),
         "wd_only": ("AdamW, WD 2.0", "#257de0", (0, (5, 2)), "s"),
         "grokfast_ema": ("Grokfast-EMA", "#f47230", (0, (3, 1, 1, 1)), "^"),
         "normproj": ("Constrained norm", "#00b894", (0, (6, 1.5, 1, 1.5)), "D"),
         "png_wd": ("PNG-WD", "#ec4647", "solid", "o")}
SCALES = [1, 2, 4, 8]


def one(d):
    rows = [r for r in csv.DictReader(open(os.path.join(d, "metrics.csv"))) if r["val_acc"] not in ("", "nan")]
    s = np.array([float(r["step"]) for r in rows]); v = np.array([float(r["val_acc"]) for r in rows])
    keep = s <= 50000; s, v = s[keep], v[keep]
    hit = np.where(v >= 84.40)[0]
    return (s[hit[0]] if len(hit) else 50000), v[-1]


fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
for m, (lab, col, ls, mk) in STYLE.items():
    st, fa = [], []
    for sc in SCALES:
        root = X8 if sc == 8 else os.path.join(INIT, f"init_x{sc}", "mnist")
        r = [one(os.path.join(root, f"mlp_{m}_s{i}")) for i in (1, 2, 3)]
        st.append([x[0] for x in r]); fa.append([x[1] for x in r])
    st, fa = np.array(st), np.array(fa)
    lw = 1.8 if m == "png_wd" else 1.1
    a.errorbar(SCALES, np.median(st, 1), yerr=[np.median(st, 1) - st.min(1), st.max(1) - np.median(st, 1)],
               color=col, ls=ls, marker=mk, ms=4, lw=lw, capsize=2, label=lab)
    b.errorbar(SCALES, fa.mean(1), yerr=fa.std(1, ddof=1), color=col, ls=ls, marker=mk, ms=4, lw=lw, capsize=2)
for ax in (a, b):
    ax.set_xscale("log", base=2); ax.set_xticks(SCALES); ax.set_xticklabels([f"×{s}" for s in SCALES])
    ax.set_xlabel("initialization multiplier")
a.set_yscale("log"); a.set_ylabel("steps to 84.40% (median, range)")
b.set_ylabel("final validation accuracy (%)")
a.legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_initscale.pdf")); fig.savefig(os.path.join(OUT, "fig_initscale.png"), dpi=150)
print("saved")
