"""Paper figures "method" (weight decay schedule and gate term) and "curves" (validation curves).

    python scripts/paper/fig_curves_method.py runs figs

runs holds modmul_mul/, mnist/, qm9/ and parity/ as written by run_all.py.
Writes fig_method.pdf and fig_curves.pdf (and .png previews).
"""
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})

GRAY, BLUE, ORANGE, AQUA, RED = "#8a8a8a", "#257de0", "#f47230", "#00b894", "#ec4647"
STYLE = {   # method -> (label, color, dash)
    "baseline": ("Baseline", GRAY, (0, (1, 1.5))),
    "wd_only": ("AdamW, WD", BLUE, (0, (5, 2))),
    "grokfast_ema": ("Grokfast-EMA", ORANGE, (0, (3, 1, 1, 1))),
    "normproj": ("Constrained norm", AQUA, (0, (6, 1.5, 1, 1.5))),
    "orthograd": ("⊥Grad", AQUA, (0, (6, 1.5, 1, 1.5))),
    "png_wd": ("PNG-WD", RED, "solid"),
}
TASKS = [  # folder, arch, title, column, methods
    ("modmul_mul", "transformer", "ModMul (x·y mod 97)", "val_acc",
     ["baseline", "wd_only", "grokfast_ema", "png_wd"]),
    ("mnist", "mlp", "MNIST (init ×8)", "val_acc",
     ["baseline", "wd_only", "grokfast_ema", "normproj", "png_wd"]),
    ("qm9", "nnconv", "QM9 (init ×3)", "val_loss",
     ["baseline", "wd_only", "grokfast_ema", "normproj", "png_wd"]),
    ("parity", "mlp", "Sparse parity (n = 43, k = 3)", "val_acc",
     ["baseline", "wd_only", "grokfast_ema", "orthograd", "png_wd"]),
]


def read_csv(path):
    with open(path) as f:
        head = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f if line.strip()]
    cols = {}
    for i, h in enumerate(head):
        vals = []
        for r in rows:
            try:
                vals.append(float(r[i]))
            except (ValueError, IndexError):
                vals.append(np.nan)
        cols[h] = np.array(vals)
    return cols


def runs_of(folder, arch, method):
    return sorted(glob.glob(os.path.join(ROOT, folder, f"{arch}_{method}_s*")))


# Figure 1: the method. Left: weight decay over training (ModMul setting). Right: norm-gate term.
def fig_method():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1.5, 1]})
    s1, L, T = 300, 500, 1500
    steps = np.arange(T)
    r = np.clip((steps - s1) / L, 0, 1)
    wd = np.where(steps <= s1, 0.0, 0.01 + (0.05 - 0.01) * (1 - np.exp(-5 * r)))
    a.axvspan(0, s1, color="#f2f2f2", lw=0)
    a.plot(steps, wd, color=RED, lw=2)
    a.axvline(s1, color="#555555", lw=0.8, ls=":")
    a.text(s1 / 2, 0.052, "Warm-up\n$\\lambda=\\lambda_1$", ha="center", va="top", fontsize=8)
    a.text(s1 + (T - s1) / 2, 0.030, "Comprehension\n$\\lambda_{2}^{\\mathrm{start}}\\to\\lambda_{2}^{\\mathrm{end}}$ over $L$ steps", ha="center", va="top", fontsize=8)
    a.text(s1 + 10, 0.002, "$s_1$: running train acc ≥ 99 %", fontsize=7.5, color="#555555")
    a.set_xlabel("optimization step")
    a.set_ylabel("weight decay $\\lambda(s)$")
    a.set_ylim(-0.002, 0.056)
    a.set_title("Phased weight decay", fontsize=9)

    x = np.linspace(0.5, 2.0, 300)
    for p, dash in [(1, (0, (5, 2))), (2, "solid"), (3, (0, (1, 1.5)))]:
        b.plot(x, 8 * np.maximum(0, x - 1) ** p, color=RED if p == 2 else GRAY, ls=dash, lw=2 if p == 2 else 1.2,
               label=f"p = {p}" + (" (default)" if p == 2 else ""))
    b.axvline(1, color="#555555", lw=0.8, ls=":")
    b.set_xlabel("norm ratio $\\|\\theta\\|/(c\\rho)$")
    b.set_ylabel("gate term $g(\\theta)$")
    b.set_ylim(-0.3, 8.5)
    b.legend(fontsize=7.5, loc="upper left")
    b.set_title("Norm gate ($\\lambda_{\\mathrm{norm}}=8$)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_method.pdf"))
    fig.savefig(os.path.join(OUT, "fig_method.png"), dpi=150)
    plt.close(fig)


# Figure 2: validation curves, median and inter-quartile band over seeds, log step axis.
def fig_curves():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))
    for ax, (folder, arch, title, col, methods) in zip(axes.flat, TASKS):
        for m in methods:
            curves = []
            for d in runs_of(folder, arch, m):
                c = read_csv(os.path.join(d, "metrics.csv"))
                curves.append((c["step"], c[col]))
            if not curves:
                continue
            grid = np.unique(np.concatenate([s for s, _ in curves]))
            grid = grid[grid >= 1]
            ys = np.array([np.interp(grid, s, y, right=np.nan) for s, y in curves])
            if col == "val_loss":
                ys = np.log10(ys)
            med = np.nanmedian(ys, 0)
            lo, hi = np.nanpercentile(ys, 25, 0), np.nanpercentile(ys, 75, 0)
            if col == "val_loss":
                med, lo, hi = 10 ** med, 10 ** lo, 10 ** hi
            label, color, dash = STYLE[m]
            ax.fill_between(grid, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(grid, med, color=color, ls=dash, lw=2 if m == "png_wd" else 1.2,
                    label=f"{label} ({len(curves)})")
        ax.set_xscale("log")
        if col == "val_loss":
            ax.set_yscale("log")
            ax.axhline(1.0, color="#555555", lw=0.6, ls=":")
            ax.set_ylabel("validation loss")
        else:
            ax.axhline(95 if folder != "mnist" else 84.4, color="#555555", lw=0.6, ls=":")
            ax.set_ylabel("validation accuracy (%)")
        ax.set_xlabel("optimization step")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, loc="upper left" if col == "val_acc" else "lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_curves.pdf"))
    fig.savefig(os.path.join(OUT, "fig_curves.png"), dpi=150)
    plt.close(fig)


fig_method()
fig_curves()
print("saved", OUT)
