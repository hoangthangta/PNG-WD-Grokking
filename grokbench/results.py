"""Read finished runs and compute the numbers reported in the tables.

    groups = load_groups(["runs/mnist"])                 # {"mlp_png_wd": [run, run, ...], ...}
    thr = resolve_threshold(groups, rel=0.95, rel_ref="mlp_baseline")
    rs = runs_at(groups["mlp_png_wd"], thr, grid=250)    # one record per seed: steps to threshold, ...

A run directory holds config.json, metrics.csv and summary.json (written by grokbench.train).
Group name = run name without the _s<seed> suffix.

Thresholds (Grokfast protocol)
    default            the threshold stored in each run (--threshold / --loss_threshold)
    rel, rel_ref       val acc >= rel x final val acc of rel_ref (mean over its seeds)    MNIST: 0.95
    le / ge            fixed val loss <= le / val acc >= ge
    loss_ref           val loss <= median (or max) over the seeds of loss_ref of their minimum val loss
grid G: steps are read only at multiples of G, so methods evaluated at different periods compare fairly.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
from dataclasses import dataclass

import numpy as np


# loading
def read_metrics(path):
    """metrics.csv -> {column: float array} (standard library only)."""
    cols = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    x = float("nan")
                cols.setdefault(k, []).append(x)
    return {k: np.asarray(v) for k, v in cols.items()}


class Run:
    def __init__(self, d):
        self.dir = d
        self.summary = json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))
        cfg = os.path.join(d, "config.json")
        self.config = json.load(open(cfg, encoding="utf-8")) if os.path.exists(cfg) else {}
        self._m = None

    @property
    def m(self):
        if self._m is None:
            self._m = read_metrics(os.path.join(self.dir, "metrics.csv"))
        return self._m

    @property
    def seed(self):
        return self.summary.get("seed")

    @property
    def regression(self):
        return np.all(np.isnan(self.m.get("val_acc", np.array([np.nan]))))


def group_of(run_name):
    return re.sub(r"_s\d+$", "", run_name)


def load_groups(roots):
    groups = {}
    for root in roots:
        for f in sorted(glob.glob(os.path.join(root, "**", "summary.json"), recursive=True)):
            r = Run(os.path.dirname(f))
            groups.setdefault(group_of(os.path.basename(r.dir)), []).append(r)
    return groups


# thresholds
@dataclass
class Threshold:
    metric: str | None = None       # "val_acc" or "val_loss"; None: the threshold stored in each run
    value: float | None = None
    note: str = ""

    def hit(self, x):
        return x >= self.value if self.metric == "val_acc" else x <= self.value


def resolve_threshold(groups, rel=None, rel_ref=None, le=None, ge=None, loss_ref=None, loss_stat="median"):
    if rel is not None:
        if rel_ref not in groups:
            raise SystemExit(f"threshold: no runs of '{rel_ref}'")
        acc = float(np.mean([r.m["val_acc"][-1] for r in groups[rel_ref]]))
        return Threshold("val_acc", rel * acc, f"val acc >= {rel * acc:.2f}% = {rel:g} x final val acc of "
                                               f"{rel_ref} ({acc:.2f}%, {len(groups[rel_ref])} seeds)")
    if loss_ref is not None:
        if loss_ref not in groups:
            raise SystemExit(f"threshold: no runs of '{loss_ref}'")
        mins = [np.nanmin(r.m["val_loss"]) for r in groups[loss_ref]]
        v = float(np.median(mins) if loss_stat == "median" else np.max(mins))
        return Threshold("val_loss", v, f"val loss <= {v:.4g} = {loss_stat} over the seeds of {loss_ref} of "
                                        f"their minimum val loss")
    if le is not None:
        return Threshold("val_loss", le, f"val loss <= {le:g}")
    if ge is not None:
        return Threshold("val_acc", ge, f"val acc >= {ge:g}%")
    return Threshold(None, None, "threshold stored in each run")


def add_threshold_args(ap):
    ap.add_argument("--rel", type=float, default=None, help="val acc >= rel x final val acc of --rel_ref")
    ap.add_argument("--rel_ref", default=None, help="e.g. baseline")
    ap.add_argument("--le", type=float, default=None, help="fixed: val loss <= le")
    ap.add_argument("--ge", type=float, default=None, help="fixed: val acc >= ge")
    ap.add_argument("--loss_ref", default=None, help="val loss <= median min val loss of this group")
    ap.add_argument("--loss_stat", default="median", choices=["median", "max"])
    ap.add_argument("--grid", type=int, default=None, help="read steps only at multiples of this")


def threshold_from_args(groups, a, arch=""):
    """Threshold from the flags of add_threshold_args; reference methods may omit the '<arch>_' prefix."""
    def full(g):
        return g if not g or not arch or g.startswith(arch + "_") else f"{arch}_{g}"
    return resolve_threshold(groups, a.rel, full(a.rel_ref), a.le, a.ge, full(a.loss_ref), a.loss_stat)


# per-run numbers
def steps_to(run, thr: Threshold, grid=None):
    """First evaluated step that meets the threshold (only multiples of `grid`); None if never."""
    m = run.m
    if thr.metric is None:                                  # threshold stored in the run's config
        c = run.config
        t = (Threshold("val_loss", c.get("loss_threshold")) if run.regression
             else Threshold("val_acc", c.get("threshold", 95.0)))
        if t.value is None:
            return None
        thr = t
    steps, x = m["step"], m[thr.metric]
    ok = thr.hit(x)
    if grid:
        ok &= (steps % grid == 0)
    i = np.flatnonzero(ok)
    return int(steps[i[0]]) if len(i) else None


def record(run, thr, grid=None):
    """One seed: steps to threshold and the other reported quantities."""
    s, m = run.summary, run.m
    st = steps_to(run, thr, grid)
    t_hit = None
    if st is not None and "train_time" in m:
        t_hit = float(m["train_time"][np.flatnonzero(m["step"] >= st)[0]])
    reg = run.regression
    return dict(seed=run.seed, steps=st, budget=int(m["step"][-1]), time_to_thr=t_hit,
                ms_per_step=s.get("ms_per_step"), train_time=s.get("train_time_s"),
                final_acc=None if reg else float(m["val_acc"][-1]),
                best_acc=None if reg else float(np.nanmax(m["val_acc"])),
                min_loss=float(np.nanmin(m["val_loss"])), final_loss=float(m["val_loss"][-1]),
                turning=s.get("turning_steps"))


def runs_at(group_runs, thr, grid=None):
    return [record(r, thr, grid) for r in group_runs]


# statistics
def censored(rs):
    """Steps per seed; seeds that never reach the threshold count as their budget."""
    return np.array([r["steps"] if r["steps"] is not None else r["budget"] for r in rs], float)


def bootstrap_ci(x, n_boot=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    means = np.random.default_rng(seed).choice(x, size=(n_boot, len(x))).mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def p_values(x, y):
    """Two-sided Mann-Whitney U and Welch t-test (x, y: one value per seed)."""
    import warnings
    from scipy import stats
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan
    if np.all(x == x[0]) and np.all(y == y[0]):
        return (1.0 if x[0] == y[0] else 0.0), np.nan
    return (float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue),
            float(stats.ttest_ind(x, y, equal_var=False).pvalue))


def best_group(groups, prefix, thr, grid=None):
    """Member of a sweep (groups starting with prefix) with most grokked seeds, then fewest steps."""
    cands = [g for g in groups if g.startswith(prefix)]

    def key(g):
        st = [r["steps"] for r in runs_at(groups[g], thr, grid) if r["steps"] is not None]
        return -len(st) / len(groups[g]), (np.mean(st) if st else np.inf)
    return min(cands, key=key) if cands else None


def mean_std(x, fmt="{:.0f}"):
    x = [v for v in x if v is not None and np.isfinite(v)]
    if not x:
        return "--"
    if len(x) == 1:
        return fmt.format(x[0])
    return f"{fmt.format(np.mean(x))} ± {fmt.format(np.std(x, ddof=1))}"
