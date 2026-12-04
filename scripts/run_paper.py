#!/usr/bin/env python
"""Every experiment of the paper, group by group. Finished runs are skipped, so a stopped group
restarts with the same command. See replicate_paper.md for what each group produces.

    python scripts/run_paper.py compare     # PNG-WD and the 11 baselines on 4 tasks
    python scripts/run_paper.py ablation    # ablation and sensitivity reported in the paper
    python scripts/run_paper.py post        # stability after grokking (ModMul, parity)
    python scripts/run_paper.py initscale   # MNIST with init x1, x2, x4
    python scripts/run_paper.py extra       # ModMul: shape of the decay rise, s1 smoothing
    python scripts/run_paper.py autowd      # automatic Comprehension decay (ModMul, parity)
    python scripts/run_paper.py tables      # every table and figure of the paper
    python scripts/run_paper.py paper --dry # all of the above, commands only

Not in the paper: diagnose (early design check), tune (equal tuning budget), scale (other
operations, more data).

Options: --tasks (compare, ablation), --devices cuda:0 cuda:1, --jobs 3 (per device), --out runs.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import configs as C  # noqa: E402

PY = sys.executable


class Runner:
    def __init__(self, a):
        self.a = a

    def call(self, cmd, must_pass=True):
        print("\n$ " + " ".join(cmd), flush=True)
        if self.a.dry and "run_all.py" not in " ".join(cmd):
            return
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        if rc and must_pass:
            sys.exit(rc)

    def run_all(self, task, methods, *extra, seeds=None, out=None):
        seeds = seeds or self.a.seeds
        cmd = [PY, "scripts/run_all.py", "--task", task, "--methods", *methods, "--devices", *self.a.devices,
               "--jobs_per_device", str(self.a.jobs), "--out_dir", out or self.a.out, *extra]
        cmd += ["--seeds", *map(str, seeds)] if seeds else []
        self.call(cmd + (["--dry_run"] if self.a.dry else []))

    def folder(self, *parts):
        return os.path.join(self.a.out, *parts)


# experiments of the paper
def g_compare(R, tasks):
    for t in tasks:
        R.run_all(t, list(C.METHODS[t]) + ["critical_window"])


def g_ablation(R, tasks):
    for t in tasks:
        R.run_all(t, ["png_wd"])                        # the fixed-s1 variants read its s1
        R.run_all(t, ["paper_ablation"])


def g_post(R, _):
    for t in ("modmul", "parity"):
        R.run_all(t, ["post"], seeds=[1, 2, 3])


def g_initscale(R, _):
    p = C.INIT_PAPER
    for scale in p["scales"]:
        R.run_all("mnist", p["methods"], "--init_scale", str(scale), "--steps", str(p["steps"]),
                  seeds=p["seeds"], out=R.folder(f"init_x{scale}"))


def g_extra(R, _):
    for name, flags in C.SHAPE_BETA.items():
        R.run_all("modmul", ["png_wd"], f"--extra={flags}", out=R.folder(name))


def g_autowd(R, _):
    for name, per_task in C.AUTO_WD.items():
        for t, flags in per_task.items():
            R.run_all(t, ["png_wd"], f"--extra={flags}", out=R.folder(name))


def g_tables(R, tasks):
    T, F = [PY, "scripts/make_tables.py"], [PY, "scripts/make_figures.py"]
    figs = "figs"
    for t in tasks:                                   # comparison, ablation, sensitivity, dynamics
        d, thr = R.folder(C.out_name(t)), C.TASKS[t]["table"]
        for table in ("compare", "ablation", "gradturn"):
            R.call(T + [table, d, "--task", t, *thr], must_pass=False)
        narrow = ["--narrow"] if t in ("modmul", "mnist") else []     # Figures 5 and 6 are half height
        R.call(F + ["dynamics", d, "--task", t, "--methods", "png_wd", *narrow,
                    "--out", f"{figs}/{t}_dynamics.pdf"], must_pass=False)
        if t == "parity":                             # 95 % is close to the ceiling: also 90 %
            R.call(T + ["compare", d, "--task", t, "--ge", "90", "--name", "parity_t90"], must_pass=False)
    for script in ("fig_teaser", "fig_curves_method", "fig_results", "fig_gradients", "fig_initscale"):
        R.call([PY, f"scripts/paper/{script}.py", R.a.out, figs], must_pass=False)
    R.call([PY, "scripts/paper/extra_tables.py", R.a.out, "docs/paper/extra.md"], must_pass=False)


# not in the paper
DIAGNOSE = ["png_wd", "abl_no_norm", "abl_no_phases", "abl_gate_always", "abl_third_phase", "abl_ref_at_s1",
            "abl_s1_min"]
SCALE = ["baseline", "wd_only", "grokfast_ema", "normproj", "cpr", "cpr_std", "png_wd"]


def g_diagnose(R, tasks):
    for t in [t for t in tasks if t in ("mnist", "parity")]:
        R.run_all(t, ["baseline", "wd_only"] + (["stablemax"] if t == "parity" else []))
        R.run_all(t, [m for m in DIAGNOSE if m in C.all_methods(t)])


def g_tune(R, tasks):
    for t in tasks:
        R.run_all(t, ["tune"], seeds=[0])
        R.run_all(t, ["tuned"])


def g_scale(R, _):
    for op in ("add", "div", "x2y2"):
        R.run_all("modmul", SCALE, "--op", op)
    R.run_all("modmul", SCALE, "--p", "113")
    R.run_all("mnist", SCALE, "--extra=--n_train 5000", out=R.folder("mnist_n5000"))
    R.run_all("qm9", SCALE, "--extra=--qm9_size 1000", out=R.folder("qm9_n1000"))


PAPER = ["compare", "ablation", "post", "initscale", "extra", "autowd", "tables"]
GROUPS = {"compare": g_compare, "ablation": g_ablation, "post": g_post, "initscale": g_initscale,
          "extra": g_extra, "autowd": g_autowd, "tables": g_tables,
          "diagnose": g_diagnose, "tune": g_tune, "scale": g_scale}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", choices=list(GROUPS) + ["paper"])
    ap.add_argument("--tasks", nargs="+", default=list(C.TASKS), choices=list(C.TASKS))
    ap.add_argument("--devices", nargs="+", default=["cuda:0"])
    ap.add_argument("--jobs", type=int, default=1, help="jobs per device")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: configs.TASKS")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--dry", action="store_true", help="print the commands only")
    a = ap.parse_args()
    R = Runner(a)
    for g in (PAPER if "paper" in a.groups else a.groups):
        print(f"\n==================== {g} ====================", flush=True)
        GROUPS[g](R, a.tasks)


if __name__ == "__main__":
    main()
