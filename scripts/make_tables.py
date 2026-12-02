#!/usr/bin/env python
"""Tables (Markdown + LaTeX) from finished runs.

    python scripts/make_tables.py compare  runs/mnist --task mnist --rel 0.95 --rel_ref baseline
    python scripts/make_tables.py ablation runs/qm9   --task qm9 --le 1.0
    python scripts/make_tables.py timing   runs/modmul_mul --task modmul
    python scripts/make_tables.py gradturn runs/parity --task parity
    python scripts/make_tables.py compare  runs/mnist --task mnist --grid 250   # old runs: common eval grid

Threshold flags (see grokbench/results.py): --rel/--rel_ref, --le, --ge, --loss_ref/--loss_stat, --grid.
Without them the threshold stored in each run is used. Files go to --out_dir (default docs/paper),
named <task>_<table>.md/.tex (or --name).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import configs as C  # noqa: E402
from grokbench import results as R  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


# writing
def tex(t):
    for a, b in (("⊥", r"$\perp$"), ("±", r"$\pm$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), (">=", r"$\geq$"),
                 ("<=", r"$\leq$"), ("×", r"$\times$"), ("%", r"\%"), ("_", r"\_"), ("<", "$<$"), (">", "$>$")):
        t = t.replace(a, b)
    return t


def write(a, table, head, rows, caption, notes=""):
    """rows: list of cell lists; a row ['--group--', name] starts a group (LaTeX midrule + header)."""
    name = f"{a.name or a.task}_{table}"
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tx = [r"\begin{table}[t]", r"\centering", r"\caption{" + tex(caption) + "}", r"\label{tab:" + name + "}",
          r"\small", r"\begin{tabular}{l" + "c" * (len(head) - 1) + "}", r"\toprule",
          " & ".join(tex(h) for h in head) + r" \\", r"\midrule"]
    for r in rows:
        if r[0] == "--group--":
            md.append(f"| **{r[1]}** |" + " |" * (len(head) - 1))
            if tx[-1] != r"\midrule":
                tx.append(r"\midrule")
            tx.append(r"\multicolumn{" + str(len(head)) + "}{l}{" + tex(r[1]) + r"} \\")
            continue
        md.append("| " + " | ".join(r) + " |")
        tx.append(" & ".join(tex(c) for c in r) + r" \\")
    tx += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    text = "\n".join(md) + (f"\n\n{notes}" if notes else "")
    print(f"\n## {name}\n{text}")
    os.makedirs(a.out_dir, exist_ok=True)
    open(os.path.join(a.out_dir, name + ".md"), "w", encoding="utf-8").write(text + "\n")
    open(os.path.join(a.out_dir, name + ".tex"), "w", encoding="utf-8").write("\n".join(tx) + "\n")


def fmt_p(p):
    return "--" if not np.isfinite(p) else (f"{p:.3f}" if p >= 0.001 else "<0.001")


# data
def load(a):
    groups = R.load_groups([a.root])
    arch = C.TASKS[a.task]["arch"]
    thr = R.threshold_from_args(groups, a, arch)
    best = R.best_group(groups, f"{arch}_cw_", thr, a.grid)     # Critical Windows: best placement
    if best:
        groups[f"{arch}_cw"] = groups[best]
        print(f"Critical Windows: best placement {best}")
    return groups, thr, arch, best


def summarise(rs):
    st = [r["steps"] for r in rs if r["steps"] is not None]
    return dict(n=len(rs), k=len(st), steps=st, cens=R.censored(rs), mean=np.mean(st) if st else np.nan,
                minloss=[r["min_loss"] for r in rs], finalloss=[r["final_loss"] for r in rs],
                final=[r["final_acc"] for r in rs],
                t=[r["time_to_thr"] for r in rs], ms=[r["ms_per_step"] for r in rs])


def thr_note(thr, grid):
    return f"Threshold: {thr.note}." + (f" Steps read on a common grid of {grid} steps." if grid else "")


# tables
def metrics_of(a):
    """Which quantities a table reports (configs.METRICS); --final adds the final val acc (post runs)."""
    m = dict(C.METRICS[a.task])
    if getattr(a, "final", False):
        m["final"] = True
    return m


def pval(x, y):
    return fmt_p(R.p_values(x, y)[0])


def compare(a):
    """Main comparison. Columns follow configs.METRICS: steps to threshold for every task, plus the final
    val acc (MNIST, post runs) or the minimum and final val loss (QM9)."""
    groups, thr, arch, best = load(a)
    M = metrics_of(a)
    ref = f"{arch}_{a.ref}"
    S = {g: summarise(R.runs_at(groups[g], thr, a.grid)) for g in groups}
    keys = a.methods or [k for k in C.PAPER_ROWS if f"{arch}_{k}" in S]
    r = S.get(ref)
    head = ["Method", "Grokked", "Steps to threshold", "Median", "Best seed", "Speed-up", "95% CI of steps",
            "p (steps)"]
    if M.get("final"):
        head += ["Final val acc (%)", "p (final acc)"]
    if M.get("minloss"):
        head += ["Min val loss", "p (min loss)", "Final val loss"]
    head += ["Time to thr. (s)", "ms/step"]
    rows = []
    for k in keys:
        g = f"{arch}_{k}"
        if g not in S:
            print(f"(no runs: {g})")
            continue
        v, is_ref = S[g], g == ref
        lo, hi = R.bootstrap_ci(v["cens"])
        label = C.LABELS.get(k, k) + (f" (best: {best[len(arch) + 4:]})" if k == "cw" and best else "")
        row = [label, f"{v['k']}/{v['n']}", R.mean_std(v["steps"]) if v["k"] else f"> {int(v['cens'].max())}",
               f"{np.median(v['cens']):.0f}", f"{min(v['steps']):.0f}" if v["k"] else "--",
               f"{r['mean'] / v['mean']:.2f}x" if r and v["k"] and np.isfinite(r["mean"]) else "--",
               "--" if not np.isfinite(lo) else f"[{lo:.0f}, {hi:.0f}]",
               "--" if is_ref or not r else pval(v["cens"], r["cens"])]
        if M.get("final"):
            row += [R.mean_std(v["final"], "{:.2f}"), "--" if is_ref or not r else pval(v["final"], r["final"])]
        if M.get("minloss"):
            row += [R.mean_std(v["minloss"], "{:.3g}"), "--" if is_ref or not r else pval(v["minloss"], r["minloss"]),
                    R.mean_std(v["finalloss"], "{:.3g}")]
        rows.append(row + [R.mean_std(v["t"], "{:.1f}"), R.mean_std(v["ms"], "{:.2f}")])
    pub = [] if a.methods and any(k.startswith("post_") for k in a.methods) else C.PUBLISHED.get(a.task, [])
    if pub:                                   # reference rows: numbers published by Grokfast (one run)
        rows.append(["--group--", "Reported by Grokfast (Lee et al., 2024), one run"])
        for label, v in pub:
            st = v.get("steps")
            row = [label, "1 run", f"{st}" if st else "--", "--", "--",
                   f"{r['mean'] / st:.2f}x" if st and r and np.isfinite(r["mean"]) else "--", "--", "--"]
            if M.get("final"):
                row += [f"{v['final']:.1f}" if "final" in v else "--", "--"]
            if M.get("minloss"):
                row += [f"{v['min_loss']:.3g}" if "min_loss" in v else "--", "--", "--"]
            rows.append(row + ["--", "--"])
    notes = (thr_note(thr, a.grid) + " Steps: mean ± std over the seeds that reach the threshold; median over all "
             "seeds (non-reaching seeds counted at their budget); best seed: fewest steps of one seed. CI: bootstrap "
             "95 % interval of the censored steps. p: two-sided Mann-Whitney U against "
             + C.LABELS.get(a.ref, a.ref) + "."
             + (" Final val acc: at the last evaluation." if M.get("final") else "")
             + (" Min val loss: lowest validation loss over the run (Grokfast protocol); final: at the last "
                "evaluation." if M.get("minloss") else "")
             + " Times: optimisation only (no evaluation), same GPU."
             + (" Grokfast rows: numbers published by Grokfast (one run, other GPU)." if pub else "")
             + (" Grokfast QM9 losses use its own target scale and are not comparable to ours."
                if pub and M.get("minloss") else ""))
    write(a, "compare", head, rows, f"Comparison on {a.task}. " + notes, notes)


def verdict(v, ref, M):
    """Ablation verdict relative to PNG-WD: steps (censored) first, then the final accuracy (MNIST) or the
    minimum val loss (QM9). A difference counts when p < 0.05 (Mann-Whitney)."""
    if ref["k"] < ref["n"] / 2:
        return "PNG-WD fails too"
    if v["k"] < v["n"] / 2:
        return "essential"
    out = []
    change = v["cens"].mean() / ref["cens"].mean() - 1
    p = R.p_values(v["cens"], ref["cens"])[0]
    if np.isfinite(p) and p < 0.05 and abs(change) >= 0.10:
        out.append("important" if change > 0.5 else ("helps" if change > 0.1 else "variant faster"))
    if M.get("final"):
        d, p = np.mean(v["final"]) - np.mean(ref["final"]), R.p_values(v["final"], ref["final"])[0]
        if np.isfinite(p) and p < 0.05 and abs(d) >= 0.2:
            out.append("variant: higher final acc" if d > 0 else "variant: lower final acc")
    if M.get("minloss"):
        d = np.mean(v["minloss"]) / np.mean(ref["minloss"]) - 1
        p = R.p_values(v["minloss"], ref["minloss"])[0]
        if np.isfinite(p) and p < 0.05 and abs(d) >= 0.05:
            out.append("variant: lower min loss" if d < 0 else "variant: higher min loss")
    return "; ".join(out) or "no effect"


def ablation(a):
    """Ablation (groups A-D) and sensitivity tables of PNG-WD, with the metrics of configs.METRICS."""
    groups, thr, arch, _ = load(a)
    M = metrics_of(a)
    ref_g = f"{arch}_png_wd"
    if ref_g not in groups:
        sys.exit(f"no {ref_g} runs in {a.root}")
    ref = summarise(R.runs_at(groups[ref_g], thr, a.grid))
    head = ["Variant", "Question", "Grokked", "Steps", "Change", "p (steps)"]
    if M.get("final"):
        head += ["Final val acc (%)", "Δ (pp)", "p (final acc)"]
    if M.get("minloss"):
        head += ["Min val loss", "Δ", "p (min loss)"]
    head += ["Verdict"]

    def cells(v, is_ref):
        out = [f"{v['k']}/{v['n']}", R.mean_std(v["steps"]),
               "--" if is_ref else f"{100 * (v['cens'].mean() / ref['cens'].mean() - 1):+.0f}%",
               "--" if is_ref else pval(v["cens"], ref["cens"])]
        if M.get("final"):
            out += [R.mean_std(v["final"], "{:.2f}"),
                    "--" if is_ref else f"{np.mean(v['final']) - np.mean(ref['final']):+.2f}",
                    "--" if is_ref else pval(v["final"], ref["final"])]
        if M.get("minloss"):
            out += [R.mean_std(v["minloss"], "{:.3g}"),
                    "--" if is_ref else f"{100 * (np.mean(v['minloss']) / np.mean(ref['minloss']) - 1):+.0f}%",
                    "--" if is_ref else pval(v["minloss"], ref["minloss"])]
        return out + ["--" if is_ref else verdict(v, ref, M)]

    rows, last = [["PNG-WD", "reference"] + cells(ref, True)], None
    for var in C.ablation(a.task):
        g = f"{arch}_{var.key}"
        if g not in groups:
            print(f"(no runs: {g})")
            continue
        if var.group != last:
            rows.append(["--group--", var.group])
            last = var.group
        rows.append([var.label, var.question] + cells(summarise(R.runs_at(groups[g], thr, a.grid)), False))
    notes = (thr_note(thr, a.grid) + " Each variant changes one thing. Change and p use the censored steps of all "
             "seeds (Mann-Whitney)."
             + (" Δ final acc in percentage points." if M.get("final") else "")
             + (" Δ min val loss relative to PNG-WD." if M.get("minloss") else "")
             + " Verdict: essential = fewer than half of the seeds reach the threshold; important > 50 % slower; "
             "helps 10-50 % slower; variant faster > 10 % faster"
             + ("; final acc differs by >= 0.2 pp" if M.get("final") else "")
             + ("; min loss differs by >= 5 %" if M.get("minloss") else "")
             + "; each with p < 0.05. Otherwise: no effect.")
    write(a, "ablation", head, rows, f"Ablation of PNG-WD on {a.task}. " + notes, notes)

    # sensitivity: one block per hyperparameter, default (png_wd) marked with *
    head = ["Hyperparameter", "Value", "Grokked", "Steps", "Change"]
    head += ["Final val acc (%)"] if M.get("final") else []
    head += ["Min val loss"] if M.get("minloss") else []
    rows = []
    for block, title in C.SENS_BLOCKS.items():
        pts = [(p.value, p.x, f"{arch}_{p.key}") for p in C.sensitivity(a.task) if p.block == block]
        pts = [t for t in pts if t[2] in groups]
        if not pts:
            continue
        dv, dx = C.sens_default(a.task, block)
        pts.append((dv + " *", dx, ref_g))
        rows.append(["--group--", title])
        for val, _, g in sorted(pts, key=lambda t: t[1]):
            v = summarise(R.runs_at(groups[g], thr, a.grid))
            row = ["", val, f"{v['k']}/{v['n']}", R.mean_std(v["steps"]),
                   "--" if g == ref_g else f"{100 * (v['cens'].mean() / ref['cens'].mean() - 1):+.0f}%"]
            row += [R.mean_std(v["final"], "{:.2f}")] if M.get("final") else []
            row += [R.mean_std(v["minloss"], "{:.3g}")] if M.get("minloss") else []
            rows.append(row)
    if rows:
        write(a, "sensitivity", head, rows, f"Sensitivity of PNG-WD on {a.task}, one hyperparameter at a time "
              "(default marked *). " + thr_note(thr, a.grid))


def timing(a):
    groups, thr, arch, _ = load(a)
    base = f"{arch}_baseline"
    ms_base = np.nanmean([r.summary.get("ms_per_step", np.nan) for r in groups.get(base, [])] or [np.nan])
    head = ["Method", "ms/step", "Overhead vs baseline", "Time to thr. (s)", "Total train time (s)"]
    rows = []
    for k in C.PAPER_ROWS:
        g = f"{arch}_{k}"
        if g in groups:
            rs = R.runs_at(groups[g], thr, a.grid)
            ms = [r["ms_per_step"] for r in rs]
            ov = f"{100 * (np.mean(ms) / ms_base - 1):+.0f}%" if np.isfinite(ms_base) else "--"
            rows.append([C.LABELS[k], R.mean_std(ms, "{:.2f}"), ov, R.mean_std([r["time_to_thr"] for r in rs], "{:.1f}"),
                         R.mean_std([r["train_time"] for r in rs], "{:.1f}")])
    write(a, "timing", head, rows, f"Training time on {a.task}: optimisation only (no evaluation), mean ± std "
          "over seeds, same GPU. " + thr_note(thr, a.grid))


def gradturn(a):
    """Gradient CV / Gini / top-10 % share at the start, at s1, at s2 and at the threshold step."""
    groups, thr, arch, _ = load(a)
    cols = [("grad_cv", "CV"), ("grad_gini", "Gini"), ("grad_top_share", "Top-10%")]
    head = ["Method", "Point", "Step"] + [c[1] for c in cols]
    rows = []
    for k in ("png_wd", "grokfast_ema", "baseline"):
        g = f"{arch}_{k}"
        if g not in groups:
            continue
        pts = {"start": [], "s1": [], "s2": [], "threshold": []}
        for run in groups[g]:
            m = run.m
            if "grad_gini" not in m:
                continue
            ev = dict((run.summary.get("turning_steps") or {}).get("auto_events", []))
            for name, step in (("start", m["step"][0]), ("s1", ev.get("s1")), ("s2", ev.get("s2")),
                               ("threshold", R.steps_to(run, thr, a.grid))):
                if step is not None:
                    i = int(np.abs(m["step"] - step).argmin())
                    pts[name].append([step] + [m[c][i] for c, _ in cols])
        for name, vals in pts.items():
            if vals:
                v = np.array(vals, float)
                rows.append([C.LABELS[k], name, R.mean_std(v[:, 0])] +
                            [R.mean_std(v[:, j + 1], "{:.3f}") for j in range(len(cols))])
    write(a, "gradturn", head, rows, f"Gradient inequality on {a.task} at the start, at the turning steps and at "
          "the threshold step (mean ± std over seeds). " + thr_note(thr, a.grid))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", choices=["compare", "ablation", "timing", "gradturn"])
    ap.add_argument("root", help="task folder, e.g. runs/mnist")
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--methods", nargs="+", default=None, help="compare: rows (default: configs.PAPER_ROWS)")
    ap.add_argument("--ref", default="grokfast_ema", help="compare: speed-up and p relative to this method")
    ap.add_argument("--name", default=None, help="file prefix (default: the task)")
    ap.add_argument("--final", action="store_true", help="also report the final val acc (runs past the threshold)")
    ap.add_argument("--out_dir", default="docs/paper")
    R.add_threshold_args(ap)
    a = ap.parse_args()
    {"compare": compare, "ablation": ablation, "timing": timing, "gradturn": gradturn}[a.table](a)


if __name__ == "__main__":
    main()
