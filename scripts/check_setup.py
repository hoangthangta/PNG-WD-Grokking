#!/usr/bin/env python
"""Check the installation and that every script runs.

    python scripts/check_setup.py              # environment, unit tests, every method on every task (few steps)
    python scripts/check_setup.py --full       # + ablation and sensitivity variants
    python scripts/check_setup.py --real       # MNIST/QM9 from ./data instead of random stand-in data

Exit code 0 when everything passes.
"""
from __future__ import annotations

import argparse
import glob
import importlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
PY = sys.executable
FAILED = []

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  -- {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def sh(cmd, timeout=3600):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return p.returncode, p.stdout + p.stderr


def environment():
    print("\n== 1. environment")
    import numpy
    import torch
    check(f"Python {sys.version.split()[0]}", sys.version_info >= (3, 9))
    check(f"PyTorch {torch.__version__}, NumPy {numpy.__version__}", True,
          f"CUDA: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or 'none'}")
    for mod in ("scipy.stats", "matplotlib.pyplot"):        # compiled against NumPy: catches ABI mismatches
        try:
            importlib.import_module(mod)
            check(f"import {mod}", True)
        except Exception as e:  # noqa: BLE001
            check(f"import {mod}", False, f"{type(e).__name__}: {e} (reinstall it for NumPy {numpy.__version__})")
    for mod in ("grokbench.train", "grokbench.results", "configs"):
        try:
            importlib.import_module(mod)
            check(f"import {mod}", True)
        except Exception as e:  # noqa: BLE001
            check(f"import {mod}", False, f"{type(e).__name__}: {e}")


def unit_tests():
    print("\n== 2. unit tests")
    rc, out = sh([PY, "-m", "pytest", "-q", "tests"])
    check("pytest tests/", rc == 0, out.strip().splitlines()[-1] if out.strip() else "")


def smoke(a, out):
    print("\n== 3. every method on every task (few steps)")
    import configs as C
    for t in C.TASKS:
        methods = ["png_wd"] + (["ablation", "sensitivity"] if a.full else [])
        main = [m for m in C.METHODS[t] if m != "png_wd"] + ["critical_window"]
        for group in (methods, main):
            rc, log = sh([PY, "scripts/run_all.py", "--task", t, "--methods", *group, "--seeds", "1",
                          "--steps", "30", "--eval_every", "10", "--devices", a.device, "--jobs_per_device",
                          str(a.jobs), "--out_dir", out, "--progress", "0"] + ([] if a.real else ["--synthetic"]))
            last = log.strip().splitlines()[-1] if log.strip() else ""
            check(f"{t}: {' '.join(group)[:60]}", rc == 0 and "0 failed" in last, last)
        n = len(glob.glob(os.path.join(out, C.out_name(t), "*", "summary.json")))
        check(f"{t}: summary.json written", n > 0, f"{n} runs")


def scripts(out):
    print("\n== 4. scripts")
    rc, log = sh([PY, "scripts/run_paper.py", "all", "--dry", "--out", out])
    check("run_paper.py all --dry", rc == 0, f"{log.count('python -m grokbench.train')} commands")
    for t, d in (("modmul", "modmul_mul"), ("qm9", "qm9")):
        for table in ("compare", "ablation", "timing"):
            rc, log = sh([PY, "scripts/make_tables.py", table, os.path.join(out, d), "--task", t,
                          "--out_dir", os.path.join(out, "tables")])
            check(f"make_tables.py {table} {t}", rc == 0, "" if rc == 0 else log.strip().splitlines()[-1])
    rc, log = sh([PY, "scripts/make_figures.py", "trace", os.path.join(out, "modmul_mul"), "--task", "modmul",
                  "--out", os.path.join(out, "trace.pdf")])
    check("make_figures.py trace", rc == 0 and os.path.exists(os.path.join(out, "trace.pdf")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--keep", action="store_true", help="keep the temporary runs")
    a = ap.parse_args()
    out = tempfile.mkdtemp(prefix="grokbench_check_")
    environment()
    unit_tests()
    smoke(a, out)
    scripts(out)
    print(f"\n{'all checks passed' if not FAILED else f'{len(FAILED)} FAILED: ' + ', '.join(FAILED)}")
    if not a.keep:
        import shutil
        shutil.rmtree(out, ignore_errors=True)
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
