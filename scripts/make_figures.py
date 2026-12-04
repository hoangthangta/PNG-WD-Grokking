#!/usr/bin/env python
"""Figures (PDF) from finished runs. Curves: mean ± std over seeds.

    python scripts/make_figures.py trace runs/mnist --task mnist --column val_acc --methods baseline png_wd
    python scripts/make_figures.py grad runs/mnist --task mnist --methods baseline grokfast_ema png_wd
    python scripts/make_figures.py heatmap runs/mnist --task mnist          # lambda_norm x p sensitivity
    python scripts/make_figures.py sensitivity runs/mnist --task mnist      # one panel per hyperparameter
    python scripts/make_figures.py initsweep runs --task mnist --rel 0.95 --rel_ref baseline
    python scripts/make_figures.py dynamics runs/mnist --task mnist          # training dynamics of PNG-WD

Output: figs/<task>_<figure>.pdf (or --out). Threshold flags as in make_tables.py.
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import configs as C  # noqa: E402
from grokbench import results as R  # noqa: E402


def mean_band(runs, column, log=False):
    """Mean and ± std band of several seeds on the union of their logged steps (NaN outside each run).
    log=True: geometric mean and band in log space, for log-scale axes."""
    series = [(r.m["step"], r.m[column]) for r in runs if column in r.m and np.isfinite(r.m[column]).any()]
    if not series:
        return None
    grid = np.unique(np.concatenate([s for s, _ in series]))
    Y = np.array([np.interp(grid, s, y, left=np.nan, right=np.nan) for s, y in series])
    if log:
        L = np.log(np.clip(Y, 1e-30, None))
        m, sd = np.nanmean(L, 0), np.nan_to_num(np.nanstd(L, 0))
        return grid, np.exp(m), np.exp(m - sd), np.exp(m + sd)
    m, sd = np.nanmean(Y, 0), np.nan_to_num(np.nanstd(Y, 0))
    lo = np.maximum(m - sd, 0) if np.nanmin(Y) >= 0 else m - sd   # non-negative quantities stay >= 0
    return grid, m, lo, m + sd


def save(fig, a, name):
    path = a.out or os.path.join("figs", f"{a.task}_{name}.pdf")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    print("saved", path)


def trace(a, groups, arch):
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in a.methods:
        band = mean_band(groups.get(f"{arch}_{k}", []), a.column)
        if band is None:
            print(f"(no data: {arch}_{k} {a.column})")
            continue
        x, m, lo, hi = band
        line, = ax.plot(x, m, label=f"{C.LABELS.get(k, k)} ({len(groups[f'{arch}_{k}'])})")
        ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.2)
    ax.set_xscale("log")
    if a.column in ("val_loss", "train_loss"):
        ax.set_yscale("log")
    ax.set_xlabel("optimization steps"); ax.set_ylabel(a.column); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    save(fig, a, a.column)


def grad(a, groups, arch):
    cols = [("grad_cv", "Gradient CV"), ("grad_gini", "Gradient Gini"), ("grad_top_share", "Top-10% share")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for k in a.methods:
        for ax, (col, title) in zip(axes, cols):
            band = mean_band(groups.get(f"{arch}_{k}", []), col)
            if band:
                x, m, lo, hi = band
                line, = ax.plot(x, m, label=C.LABELS.get(k, k))
                ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.2)
                ax.set_title(title); ax.set_xscale("log"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    save(fig, a, "grad_metrics")


def heatmap(a, groups, arch, thr):
    cells = {}
    for p in C.sensitivity(a.task):
        if p.block == "norm" and f"{arch}_{p.key}" in groups:
            l, q = (float(x) for x in p.value.split(","))
            cells[(l, q)] = groups[f"{arch}_{p.key}"]
    if f"{arch}_png_wd" in groups:
        cells[(8.0, 2.0)] = groups[f"{arch}_png_wd"]
    if not cells:
        sys.exit("no sens_norm_* runs")
    lams, pows = sorted({k[0] for k in cells}), sorted({k[1] for k in cells})
    M = np.full((len(lams), len(pows)), np.nan)
    fig, ax = plt.subplots(figsize=(1.6 * len(pows) + 2, 0.8 * len(lams) + 1.5))
    for (l, q), runs in cells.items():
        rs = R.runs_at(runs, thr, a.grid)
        M[lams.index(l), pows.index(q)] = R.censored(rs).mean()
        k = sum(r["steps"] is not None for r in rs)
        ax.text(pows.index(q), lams.index(l), f"{R.censored(rs).mean():.0f}" + ("" if k == len(rs) else f"\n{k}/{len(rs)}"),
                ha="center", va="center", fontsize=9, color="white")
    im = ax.imshow(np.log10(M), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(pows)), [f"p={q:g}" for q in pows])
    ax.set_yticks(range(len(lams)), [f"λ={l:g}" for l in lams])
    fig.colorbar(im, ax=ax, label="log10 steps (censored)")
    save(fig, a, "norm_heatmap")


def sensitivity(a, groups, arch, thr):
    blocks = [b for b in C.SENS_BLOCKS if b != "norm"]
    fig, axes = plt.subplots(1, len(blocks), figsize=(3.4 * len(blocks), 3), squeeze=False)
    for ax, b in zip(axes[0], blocks):
        pts = [(p.x, f"{arch}_{p.key}") for p in C.sensitivity(a.task) if p.block == b]
        pts.append((C.sens_default(a.task, b)[1], f"{arch}_png_wd"))
        pts = sorted((x, R.censored(R.runs_at(groups[g], thr, a.grid))) for x, g in pts if g in groups)
        if pts:
            ax.errorbar([x for x, _ in pts], [c.mean() for _, c in pts], yerr=[c.std() for _, c in pts],
                        marker="o", capsize=3)
            ax.plot([C.sens_default(a.task, b)[1]], [dict(pts).get(C.sens_default(a.task, b)[1], np.array([np.nan])).mean()],
                    marker="*", ms=12, color="C3")
        ax.set_title(C.SENS_BLOCKS[b], fontsize=9); ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("steps to threshold (censored)")
    save(fig, a, "sensitivity")


def initsweep(a, arch):
    """Steps to threshold versus init scale: folders <root>/init_x<c>/<task folder>."""
    fig, ax = plt.subplots(figsize=(6, 4))
    scales = {"mnist": [1, 2, 4, 8], "qm9": [1, 2, 3, 5], "modmul": [1, 2, 4]}[a.task]
    for k in a.methods:
        xs, ms, sds = [], [], []
        for c in scales:
            d = os.path.join(a.root, f"init_x{c}", C.out_name(a.task))
            if not os.path.isdir(d):
                continue
            groups = R.load_groups([d])
            if f"{arch}_{k}" not in groups:
                continue
            thr = R.threshold_from_args(groups, a, arch)
            st = R.censored(R.runs_at(groups[f"{arch}_{k}"], thr, a.grid))
            xs.append(c); ms.append(st.mean()); sds.append(st.std())
        if xs:
            ax.errorbar(xs, ms, yerr=sds, marker="o", capsize=3, label=C.LABELS.get(k, k))
    ax.set_xlabel("initialisation scale"); ax.set_ylabel("steps to threshold (censored)")
    ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    save(fig, a, "init_sweep")


BLUE, ORANGE = "#2f6db5", "#d9782f"          # categorical slots 1 and 2


def dynamics(a, groups, arch):
    """Training dynamics of one method (default png_wd): accuracy, loss, norm ratio, weight decay,
    gradient Gini / top-10 % share and CV. Mean ± std over seeds; dotted lines at the mean s1 and s2."""
    k = a.methods[0] if a.methods and a.methods[0] != "baseline" else "png_wd"
    runs = groups.get(f"{arch}_{k}", [])
    if not runs:
        sys.exit(f"no runs of {arch}_{k}")
    ev = [dict((r.summary.get("turning_steps") or {}).get("auto_events", [])) for r in runs]
    turns = {n: np.mean([e[n] for e in ev if n in e]) for n in ("s1", "s2") if any(n in e for e in ev)}
    reg = a.task in C.REGRESSION
    panels = ([] if reg else [("Accuracy (%)", [("train_acc", "train"), ("val_acc", "validation")], "linear")]) + [
        ("Loss", [("train_loss", "train"), ("val_loss", "validation")], "log"),
        ("Norm ratio ||θ|| / ρ", [("norm_ratio", None)], "linear"),
        ("Weight decay", [("weight_decay", None)], "linear"),
        ("Gradient Gini and top-10% share", [("grad_gini", "Gini"), ("grad_top_share", "top-10% share")], "linear"),
        ("Gradient CV", [("grad_cv", None)], "linear")]
    if mean_band(runs, "norm_ratio") is None:            # gate off: show the weight norm itself
        panels = [("Weight norm ||θ||", [("weight_norm", None)], "linear") if p[0].startswith("Norm") else p
                  for p in panels]
    nr, nc = 2, 3
    fig, axes = plt.subplots(nr, nc, figsize=(13, 5.7) if a.narrow else (13, 5.2))
    for ax, (title, series, yscale) in zip(axes.flat, panels):
        ax.tick_params(labelsize=14)
        for (col, name), color, ls in zip(series, (BLUE, ORANGE), ("solid", (0, (5, 2)))):
            band = mean_band(runs, col, log=yscale == "log")
            if band is None:
                continue
            x, m, lo, hi = band
            ax.plot(x, m, color=color, lw=2, ls=ls, label=name)
            ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
        for n, step in turns.items():
            ax.axvline(step, color="#444444", ls=":", lw=2.0)
            ax.text(step, 1.0, f" ${n[0]}_{n[1]}$", transform=ax.get_xaxis_transform(), color="#222222", fontsize=17,
                    fontweight="bold", va="top")
        if title == "Weight decay":
            ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1], 1e-12) * 1.1)
        if title.startswith("Norm ratio"):
            ax.axhline(1.0, color="#9c9c9c", lw=1)
        if a.narrow and title.startswith("Gradient Gini"):
            title = "Gradient"
        if a.narrow and title.startswith("Accuracy"):
            title = "Acc. (%)"
        ax.set_title(title, fontsize=16, loc="left" if a.narrow else "center"); ax.set_xscale("log"); ax.set_yscale(yscale)
        if yscale == "log":
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if len(series) > 1:
            if a.narrow:                                  # half height: legend above the panel, right
                ax.set_title(title, fontsize=16, loc="left")
                ax.legend(fontsize=13, frameon=False, handlelength=1.4, ncol=2, loc="lower right",
                          bbox_to_anchor=(1.02, 0.98), columnspacing=0.5, handletextpad=0.25, borderaxespad=0)
            else:
                lo, hi = ax.get_ylim()                    # free a band at the bottom for the legend
                ax.set_yticks([t for t in ax.get_yticks() if lo <= t <= hi])
                if yscale == "log":
                    ax.set_ylim(lo / (hi / lo) ** 0.45, hi)
                else:
                    ax.set_ylim(lo - 0.45 * (hi - lo), hi)
                ax.legend(fontsize=14, frameon=False, handlelength=2.0, ncol=2, loc="lower center",
                          columnspacing=0.8, handletextpad=0.4)
    for i, ax in enumerate(axes.flat):
        if i >= len(panels):
            ax.axis("off")
            axes.flat[i - nc].set_xlabel("optimization steps", fontsize=15)   # label the panel above
    for ax in axes[-1]:
        ax.set_xlabel("optimization steps", fontsize=15)
    fig.tight_layout(h_pad=0.6, w_pad=1.0)
    save(fig, a, f"{k}_dynamics")
    png = (a.out or os.path.join("figs", f"{a.task}_{k}_dynamics.pdf")).replace(".pdf", ".png")
    fig.savefig(png, dpi=150)
    print("saved", png)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=["trace", "grad", "heatmap", "sensitivity", "initsweep", "dynamics"])
    ap.add_argument("root")
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--methods", nargs="+", default=["baseline", "grokfast_ema", "normproj", "cpr_std", "png_wd"])
    ap.add_argument("--column", default="val_acc", help="trace: a metrics.csv column (val_loss, norm_ratio, ...)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--narrow", action="store_true", help="dynamics: half-height figure")
    R.add_threshold_args(ap)
    a = ap.parse_args()
    arch = C.TASKS[a.task]["arch"]
    if a.figure == "initsweep":
        return initsweep(a, arch)
    groups = R.load_groups([a.root])
    thr = R.threshold_from_args(groups, a, arch)
    {"trace": lambda: trace(a, groups, arch), "grad": lambda: grad(a, groups, arch),
     "heatmap": lambda: heatmap(a, groups, arch, thr), "dynamics": lambda: dynamics(a, groups, arch),
     "sensitivity": lambda: sensitivity(a, groups, arch, thr)}[a.figure]()


if __name__ == "__main__":
    main()
