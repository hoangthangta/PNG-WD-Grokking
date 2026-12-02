"""Paper tables of the extra experiments, as Markdown:
shape and smoothing (ModMul), automatic decay (ModMul, parity), init scale (MNIST) and stability
after grokking (ModMul, parity, 5,000 and 20,000 steps past the threshold).

    python scripts/paper/extra_tables.py runs docs/paper/extra.md

Missing folders are skipped. p-values: two-sided Mann-Whitney U against png_wd of the main runs.
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.stats import mannwhitneyu

ROOT, OUT = sys.argv[1], sys.argv[2]
BUDGET = 50_000
TASK = {"modmul": ("modmul_mul", "transformer"), "parity": ("parity", "mlp"), "mnist": ("mnist", "mlp")}


def read_csv(path):
    rows = [r for r in csv.DictReader(open(path)) if r.get("val_acc") not in ("", "nan", None)]
    return {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows]) for k in rows[0]}


def seed_of(path):
    return int(re.search(r"_s(\d+)$", path.rstrip("/")).group(1))


def runs(folder, arch, method):
    return sorted(glob.glob(os.path.join(folder, f"{arch}_{method}_s*")), key=seed_of)


def first_step(m, thr, max_step=None):
    s, v = m["step"], m["val_acc"]
    if max_step is not None:
        s, v = s[s <= max_step], v[s <= max_step]
    hit = np.where(v >= thr)[0]
    return float(s[hit[0]]) if len(hit) else None


def steps(dirs, thr=95.0, max_step=None):
    """Steps to threshold per seed; seeds that never reach it count at the budget."""
    out = []
    for d in dirs:
        t = first_step(read_csv(os.path.join(d, "metrics.csv")), thr, max_step)
        out.append(t if t is not None else BUDGET)
    return out


def describe(x):
    ok = [v for v in x if v < BUDGET]
    sd = np.std(ok, ddof=1) if len(ok) > 1 else 0.0
    return f"{len(ok)}/{len(x)}", (f"{np.mean(ok):,.0f} ± {sd:,.0f}" if ok else "--")


def pval(x, ref):
    return f"{mannwhitneyu(x, ref).pvalue:.3f}" if x and ref else "--"


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def held_decay(dirs):
    vals = []
    for d in dirs:
        ev = json.load(open(os.path.join(d, "summary.json")))["turning_steps"]["auto_events"]
        vals += [e[2] for e in ev if e[0] == "auto_wd"]
    return f"{np.median(vals):.3g} [{min(vals):.3g}, {max(vals):.3g}]" if vals else "--"


def stability(d):
    """Drops below 90 %, lowest val acc, share of evaluations below 95 % and final val acc after the threshold."""
    m = read_csv(os.path.join(d, "metrics.csv"))
    i = np.where(m["val_acc"] >= 95)[0]
    if not len(i):
        return None
    v = m["val_acc"][i[0]:]
    return [int(np.sum((v[:-1] >= 90) & (v[1:] < 90))), v.min(), 100 * np.mean(v < 95), v[-1]]


parts = []
mm_folder, mm_arch = TASK["modmul"]
ref_mm = steps(runs(os.path.join(ROOT, mm_folder), mm_arch, "png_wd"))

# shape of the Comprehension rise and smoothing of the s1 detector (ModMul)
rows = []
for name in ("shape_linear", "shape_cosine", "shape_jump", "beta_0.5", "beta_0.99"):
    d = runs(os.path.join(ROOT, name, mm_folder), mm_arch, "png_wd")
    if d:
        x = steps(d)
        rows.append([name, *describe(x), pval(x, ref_mm)])
if rows:
    parts.append("## ModMul: shape of the Comprehension rise and s1 smoothing\n\n"
                 + table(["variant", "grokked", "steps", "p"], [["png_wd", *describe(ref_mm), "--"]] + rows))

# automatic Comprehension decay (ModMul, parity)
rows = []
for task in ("modmul", "parity"):
    folder, arch = TASK[task]
    ref = steps(runs(os.path.join(ROOT, folder), arch, "png_wd"))
    for name in ("auto_x0.25", "auto_x1", "auto_x4"):
        d = runs(os.path.join(ROOT, name, folder), arch, "png_wd")
        if d:
            x = steps(d)
            rows.append([task, name, *describe(x), held_decay(d), pval(x, ref)])
if rows:
    parts.append("## Automatic Comprehension decay\n\n"
                 + table(["task", "start", "grokked", "steps", "held decay", "p"], rows))

# initialisation scale (MNIST): steps to 84.40 % within 50,000 steps and final val acc at 50,000
rows = []
for scale in (1, 2, 4, 8):
    folder = os.path.join(ROOT, "mnist") if scale == 8 else os.path.join(ROOT, f"init_x{scale}", "mnist")
    for m in ("baseline", "wd_only", "grokfast_ema", "normproj", "png_wd", "abl_no_norm"):
        d = runs(folder, "mlp", m)[:3]
        if not d:
            continue
        x = steps(d, thr=84.40, max_step=BUDGET)
        fin = []
        for r in d:
            mm = read_csv(os.path.join(r, "metrics.csv"))
            fin.append(mm["val_acc"][mm["step"] <= BUDGET][-1])
        rows.append([f"x{scale}", m, f"{np.median(x):,.0f}", f"{np.mean(fin):.2f} ± {np.std(fin, ddof=1):.2f}"])
if rows:
    parts.append("## MNIST: initialisation scale (3 seeds)\n\n"
                 + table(["init", "method", "median steps", "final val acc"], rows))

# stability after grokking (post runs, 3 seeds)
rows = []
for task in ("modmul", "parity"):
    folder, arch = TASK[task]
    groups = sorted({re.sub(r"_s\d+$", "", os.path.basename(p))
                     for p in glob.glob(os.path.join(ROOT, folder, f"{arch}_post_*"))})
    for g in groups:
        st = [stability(d) for d in runs(os.path.join(ROOT, folder), arch, g[len(arch) + 1:])]
        st = [s for s in st if s]
        if st:
            a = np.array(st)
            rows.append([task, g[len(arch) + 1:], f"{a[:, 0].mean():.1f}", f"{a[:, 1].min():.1f}",
                         f"{a[:, 2].mean():.1f}%", f"{a[:, 3].mean():.2f} ± {a[:, 3].std(ddof=1):.2f}"])
if rows:
    parts.append("## Stability after grokking (3 seeds)\n\n"
                 + table(["task", "method", "drops < 90 %", "lowest", "below 95 %", "final"], rows))

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(parts))
print("\n".join(parts))
