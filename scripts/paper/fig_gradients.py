"""Paper figure "gradients" and the Gini table: gradient inequality of four methods on four tasks.

    python scripts/paper/fig_gradients.py runs figs

The statistics are logged on the raw loss gradient, before any filter, projection or weight decay,
so they compare across methods. Writes fig_gradients.pdf, grad_turning.csv and prints the table
and the rank correlations used in the paper.
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})

GRAY, BLUE, ORANGE, AQUA, RED = "#6e6e6e", "#2f6db5", "#d9782f", "#1b9e77", "#c8302f"
STYLE = {
    "baseline": ("Baseline", GRAY, (0, (1, 1.2))),
    "wd_only": ("AdamW, WD", BLUE, (0, (5, 2))),
    "grokfast_ema": ("Grokfast-EMA", ORANGE, (0, (4, 1.5, 1, 1.5))),
    "png_wd": ("PNG-WD", AQUA, "solid"),
}
METHODS = list(STYLE)
TASKS = [  # folder, arch, title, threshold column, threshold, direction
    ("modmul_mul", "transformer", "ModMul", "val_acc", 95.0, "ge"),
    ("mnist", "mlp", "MNIST", "val_acc", 84.40, "ge"),
    ("qm9", "nnconv", "QM9", "val_loss", 1.0, "le"),
    ("parity", "mlp", "Sparse parity", "val_acc", 95.0, "ge"),
]
ROWS = [("grad_gini", "gradient Gini"), ("grad_top_share", "top-10% share"), ("grad_cv", "gradient CV")]


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k in rows[0]:
        try:
            out[k] = np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
        except ValueError:
            pass
    return out


def runs(folder, arch, method):
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, folder, f"{arch}_{method}_s*"))):
        m = read(os.path.join(d, "metrics.csv"))
        ok = ~np.isnan(m["grad_gini"])
        out.append({k: v[ok] for k, v in m.items()})
    return out


def first_step(m, col, thr, how):
    hit = m[col] >= thr if how == "ge" else m[col] <= thr
    return float(m["step"][hit.argmax()]) if hit.any() else None


def smooth(y, k=5):
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.array([np.median(pad[i:i + k]) for i in range(len(y))])


# figure: 4 tasks (rows) x 3 metrics (columns)
fig, axes = plt.subplots(4, 3, figsize=(7.2, 7.6), sharex="row")
table = []
for j, (folder, arch, title, col, thr, how) in enumerate(TASKS):
    for meth in METHODS:
        rs = runs(folder, arch, meth)
        if not rs:
            continue
        label, color, dash = STYLE[meth]
        grid = np.unique(np.concatenate([r["step"] for r in rs]))
        bins = np.unique(np.geomspace(grid[0], grid[-1], 90).round())   # log-spaced bins for a smooth curve
        for i, (key, _) in enumerate(ROWS):
            ys = np.array([np.interp(grid, r["step"], r[key], right=np.nan) for r in rs])
            med = np.nanmedian(ys, 0)
            idx = np.clip(np.searchsorted(bins, grid), 0, len(bins) - 1)
            xb = np.array([np.median(grid[idx == b]) for b in np.unique(idx)])
            yb = np.array([np.nanmedian(med[idx == b]) for b in np.unique(idx)])
            ax = axes[j, i]
            ax.plot(xb, yb, color=color, ls=dash, lw=2.0 if meth == "png_wd" else 1.5, alpha=1.0,
                    zorder=3 if meth == "png_wd" else 2, label=label if (i == 0 and j == 0) else None)
            # median threshold step of the method, marked on the curve
            ts = [first_step(r, col, thr, how) for r in rs]
            ts = [t for t in ts if t is not None]
            if len(ts) * 2 > len(rs):
                t = np.median(ts)
                ax.plot([t], [np.interp(t, xb, yb)], "o", ms=5, color=color,
                        mec="white", mew=0.8, zorder=5)
        # turning analysis per run: minimum of the smoothed Gini before the threshold step
        for r, seed in zip(rs, range(1, len(rs) + 1)):
            t = first_step(r, col, thr, how)
            if t is None:
                continue
            pre = r["step"] <= t
            g = smooth(r["grad_gini"][pre])
            k = int(np.argmin(g))
            table.append({"task": title, "method": meth, "seed": seed, "t_threshold": t,
                          "s_gini_min": float(r["step"][pre][k]), "gini_start": float(g[0]),
                          "gini_min": float(g[k]), "gini_at_threshold": float(g[-1])})
    axes[j, 0].set_ylabel(title, fontsize=10)
    for i in range(3):
        axes[j, i].set_xscale("log")
for i, (_, lab) in enumerate(ROWS):
    axes[0, i].set_title(lab[0].upper() + lab[1:], fontsize=10)
    axes[-1, i].set_xlabel("optimization step")
fig.legend(loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 1.0), handlelength=3)
fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.8)
fig.savefig(os.path.join(OUT, "fig_gradients.pdf"))
fig.savefig(os.path.join(OUT, "fig_gradients.png"), dpi=150)

with open(os.path.join(OUT, "grad_turning.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)

# summary printed for the paper
print(f"{'task':14s}{'method':14s}{'n':>3s}{'t*':>8s}{'s_min':>8s}{'lead':>8s}{'G0':>7s}{'Gmin':>7s}{'G(t*)':>7s}{'rise>0':>7s}")
for title in [t[2] for t in TASKS]:
    rows = [r for r in table if r["task"] == title]
    for meth in METHODS:
        rr = [r for r in rows if r["method"] == meth]
        if not rr:
            continue
        f = lambda k: np.median([r[k] for r in rr])
        rise = sum(r["gini_at_threshold"] > r["gini_min"] + 0.01 for r in rr)
        print(f"{title:14s}{meth:14s}{len(rr):3d}{f('t_threshold'):8.0f}{f('s_gini_min'):8.0f}"
              f"{f('t_threshold') - f('s_gini_min'):8.0f}{f('gini_start'):7.3f}{f('gini_min'):7.3f}"
              f"{f('gini_at_threshold'):7.3f}{rise:4d}/{len(rr)}")
    a = [r["s_gini_min"] for r in rows]
    b = [r["t_threshold"] for r in rows]
    rho, p = spearmanr(a, b)
    print(f"{title}: Spearman(s_gini_min, t_threshold) over {len(rows)} runs = {rho:.2f} (p = {p:.1e})")
