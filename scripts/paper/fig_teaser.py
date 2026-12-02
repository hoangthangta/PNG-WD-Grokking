"""Paper figure "teaser": (a) ModMul, timing of weight decay; (b) MNIST x8, excess norm;
(c) median steps relative to the fastest method on each task.

    python scripts/paper/fig_teaser.py runs figs

Panel (c) uses the median steps to the threshold over all seeds (non-reaching seeds counted at their
budget), computed from the runs with the thresholds of the comparison tables.
"""
import csv
import json
import glob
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
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "legend.frameon": False, "pdf.fonttype": 42})
GRAY, BLUE, ORANGE, AQUA, RED = "#8a8a8a", "#257de0", "#f47230", "#00b894", "#ec4647"


def curves(folder, group, col="val_acc"):
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, folder, group + "_s*"))):
        rows = [r for r in csv.DictReader(open(os.path.join(d, "metrics.csv"))) if r[col] not in ("", "nan")]
        out.append((np.array([float(r["step"]) for r in rows]), np.array([float(r[col]) for r in rows])))
    grid = np.unique(np.concatenate([s for s, _ in out])); grid = grid[grid >= 1]
    return grid, np.nanmedian([np.interp(grid, s, y, right=np.nan) for s, y in out], 0)


fig = plt.figure(figsize=(7.2, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35])
a, b, c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

for g, lab, col, ls, lw in [("transformer_abl_no_warmup_wd", "WD from step 0", ORANGE, (0, (3, 1, 1, 1)), 1.1),
                            ("transformer_abl_no_wd_raise", "WD not raised", BLUE, (0, (5, 2)), 1.1),
                            ("transformer_png_wd", "PNG-WD", RED, "solid", 1.8)]:
    x, y = curves("modmul_mul", g); a.plot(x, y, color=col, ls=ls, lw=lw, label=lab)
s1 = [json.load(open(f))["turning_steps"]["s1"] for f in glob.glob(os.path.join(ROOT, "modmul_mul", "transformer_png_wd_s*", "summary.json"))]
if s1:
    a.axvline(np.median(s1), color="#555555", ls=":", lw=0.9)
    a.text(np.median(s1), 99, "memorized", ha="center", va="bottom", fontsize=6.3, color="#555555")
a.set_xscale("log"); a.set_xlim(10, 5e4); a.set_xticks([1e1, 1e2, 1e3, 1e4]); a.set_ylabel("validation accuracy (%)"); a.set_xlabel("step")
a.set_title("(a) Standard init: timing of WD", fontsize=8.5, pad=10); a.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handlelength=1.8, columnspacing=1.0)

for g, lab, col, ls, lw in [("mlp_abl_no_norm", "init ×8, no gate", BLUE, (0, (5, 2)), 1.1),
                            ("mlp_std_init", "standard init", AQUA, (0, (6, 1.5, 1, 1.5)), 1.1),
                            ("mlp_png_wd", "init ×8, PNG-WD", RED, "solid", 1.8)]:
    x, y = curves("mnist", g); b.plot(x, y, color=col, ls=ls, lw=lw, label=lab)
b.set_xscale("log"); b.set_xlim(1, 1e5); b.set_xticks([1, 1e1, 1e2, 1e3, 1e4, 1e5]); b.set_ylim(0, 95); b.set_xlabel("step")
b.set_title("(b) Large init: excess norm", fontsize=8.5, pad=10); b.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handlelength=1.8, columnspacing=1.0)

# (c) median steps / fastest median per task; X = fewer than half of the seeds reach the threshold
tasks = ["ModMul", "MNIST", "QM9", "Parity"]
# (median steps, seeds reached, seeds) per task, as in the comparison tables
TASK_RUNS = [("modmul_mul", "transformer", {}), ("mnist", "mlp", {"rel": 0.95, "rel_ref": "mlp_baseline"}),
             ("qm9", "nnconv", {"le": 1.0}), ("parity", "mlp", {})]
METHODS = {"AdamW, WD": "wd_only", "Grokfast-EMA": "grokfast_ema", "⊥Grad": "orthograd",
           "CvAdamW": "cvadamw", "Constrained norm": "normproj", "PNG-WD": "png_wd"}
ROWS = {n: [] for n in METHODS}
for folder, arch, thr_args in TASK_RUNS:
    groups = R.load_groups([os.path.join(ROOT, folder)])
    thr = R.resolve_threshold(groups, **thr_args)
    for n, m in METHODS.items():
        rs = R.runs_at(groups[f"{arch}_{m}"], thr)
        reached = sum(r["steps"] is not None for r in rs)
        ROWS[n].append((float(np.median(R.censored(rs))), reached, len(rs)))
for n in ROWS:
    print(f"{n:18s}", "  ".join(f"{med:7.0f} {k}/{t}" for med, k, t in ROWS[n]))
names = list(ROWS)
# rank of each method on each task by median steps (1 = fastest); 0 = fails (fewer than half of the seeds reach it)
ok = lambda n, j: ROWS[n][j][1] * 2 > ROWS[n][j][2]
rank = {n: [] for n in names}
for j in range(4):
    order = sorted([n for n in names if ok(n, j)], key=lambda n: ROWS[n][j][0])
    for n in names:
        rank[n].append(order.index(n) + 1 if ok(n, j) else 0)
worst = {n: (len(names) + 1 if 0 in rank[n] else max(rank[n])) for n in names}
rows = sorted(names, key=lambda n: (worst[n], sum(rank[n])))
cols = tasks + ["Worst"]
from matplotlib.colors import ListedColormap
greens = ["#1a7f4b", "#4caf7a", "#8fd0a8", "#c9e9d4", "#e9f5ee", "#f4faf6"]
for i, n in enumerate(rows):
    vals = rank[n] + [worst[n] if worst[n] <= len(names) else 0]
    for j, r in enumerate(vals):
        face = "#f4c7c3" if r == 0 else greens[r - 1]
        c.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=face, edgecolor="white", lw=1.5))
        txt = "fail" if r == 0 else {1: "1st", 2: "2nd", 3: "3rd"}.get(r, f"{r}th")
        c.text(j, i, txt, ha="center", va="center", fontsize=6.8,
               color="white" if r in (1, 2) else ("#a01818" if r == 0 else "#222222"),
               fontweight="bold" if n == "PNG-WD" else "normal")
i0 = rows.index("PNG-WD")
c.add_patch(plt.Rectangle((-0.5, i0 - 0.5), len(cols), 1, fill=False, edgecolor=RED, lw=1.6))
c.axvline(3.5, color="white", lw=4)
c.set_xlim(-0.5, len(cols) - 0.5); c.set_ylim(len(rows) - 0.5, -0.5)
c.set_xticks(range(len(cols))); c.set_xticklabels(cols, fontsize=6.5); c.xaxis.tick_top()
c.set_yticks(range(len(rows))); c.set_yticklabels(rows, fontsize=7); c.grid(False)
for sp in c.spines.values(): sp.set_visible(False)
c.tick_params(length=0)
c.set_title("(c) Rank by median steps to the threshold", fontsize=8.5, pad=18)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_teaser.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(OUT, "fig_teaser.png"), dpi=160, bbox_inches="tight")
print("saved")
