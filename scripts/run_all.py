#!/usr/bin/env python
"""Run methods x seeds of one task, in parallel, skipping finished runs. Settings come from configs.py.

    python scripts/run_all.py --task mnist --methods baseline png_wd --seeds 1 2 3 4 5
    python scripts/run_all.py --task modmul --methods ablation --devices cuda:0 cuda:1 --jobs_per_device 2
    python scripts/run_all.py --task qm9 --methods tune --seeds 0      # tuning grid on seed 0
    python scripts/run_all.py --task qm9 --methods tuned               # best tuned configs, paper seeds
    python scripts/run_all.py --task parity --dry_run                  # print the commands only

--methods takes method names of configs.py or the groups critical_window, ablation, sensitivity,
paper_ablation, post, tune, tuned. Default: the main comparison (configs.METHODS + Critical Windows).
Default seeds: configs.TASKS. --extra adds flags to every run (use a separate --out_dir).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
import configs as C  # noqa: E402

for _s in (sys.stdout, sys.stderr):          # Windows consoles: print symbols such as ⊥ safely
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


# which runs
def tuned_methods(task, tune_dir, arch):
    """Best configuration of each tuning grid (most grokked, then fewest steps; QM9: lowest min loss)."""
    out = {}
    for m, grid in C.TUNE[task].items():
        best = None
        for i, g in enumerate(grid):
            files = glob.glob(os.path.join(tune_dir, f"{arch}_tune_{m}__{i}_s*", "summary.json"))
            if not files:
                continue
            S = [json.load(open(f, encoding="utf-8")) for f in files]
            steps = [next((v for k, v in s.items() if k.startswith("steps_to_val")), None) for s in S]
            hit = [x for x in steps if x is not None]
            score = (len(hit), -(sum(hit) / len(hit)) if hit else -1e18,
                     -sum(s["min_val_loss"] for s in S) / len(S) if task in C.REGRESSION else 0)
            if best is None or score > best[0]:
                best = (score, i, g)
        if best:
            out[f"{m}_tuned"] = C.METHODS[task][m] + " " + best[2]
            print(f"[tuned] {m}: config {best[1]} ({best[2]})")
    return out


def fill_s1(margs, out_dir, arch, seed):
    """Replace {S1*k} by k x the online s1 of png_wd (same seed); None if that run is not finished."""
    m = re.search(r"\{S1\*([\d.]+)\}", margs)
    if not m:
        return margs
    f = os.path.join(out_dir, f"{arch}_png_wd_s{seed}", "summary.json")
    if not os.path.exists(f):
        return None
    events = dict(json.load(open(f, encoding="utf-8")).get("turning_steps", {}).get("auto_events", []))
    if "s1" not in events:
        return None
    return margs.replace(m.group(0), str(max(1, round(float(m.group(1)) * events["s1"]))))


def build_jobs(a):
    t = C.TASKS[a.task]
    arch = t["arch"]
    out_dir = os.path.join(a.out_dir, C.out_name(a.task, a.op, a.p))
    table = C.all_methods(a.task)
    if a.methods and any(m == "tuned" or m.endswith("_tuned") for m in a.methods):
        table.update(tuned_methods(a.task, a.tune_dir or out_dir, arch))
    names = []
    for m in a.methods or (list(C.METHODS[a.task]) + list(C.cw_methods(a.task))):
        if m in C.ALIASES:
            names += C.ALIASES[m](a.task)
        elif m == "tuned":
            names += [k for k in table if k.endswith("_tuned")]
        elif m in table:
            names.append(m)
        else:
            sys.exit(f"unknown method '{m}' for {a.task}")

    jobs, waiting = [], []
    for m in names:
        steps = a.steps or t.get("long", {}).get(m, t["steps"])
        for seed in a.seeds or t["seeds"]:
            name = f"{arch}_{m}_s{seed}"
            margs = fill_s1(table[m], out_dir, arch, seed)
            if margs is None:
                waiting.append(name)
                continue
            cmd = (f"{C.train_task_flags(a.task, a.op, a.p)} --arch {arch} --init_scale {a.init_scale or t['init_scale']} "
                   f"--steps {steps} --eval_every {a.eval_every or t['eval_every']} "
                   f"--eval_dense_every {C.DENSE_EVERY} --eval_dense_until {t['dense_until']} {t['flags']} "
                   f"--seed {seed} --out_dir {out_dir} --run_name {name} {margs} "
                   f"{'--synthetic' if a.synthetic else ''} {a.extra}")
            jobs.append((name, out_dir, shlex.split(cmd)))
    if waiting:
        print(f"note: {len(waiting)} fixed-s1 runs wait for png_wd (e.g. {waiting[0]}); run --methods png_wd first")
    return jobs


# running: one worker thread per job slot, a monitor thread prints progress
RUNNING = {}          # run name -> (metrics.csv, total steps, start time)


def last_row(path):
    try:
        lines = open(path, encoding="utf-8").read().strip().splitlines()
        return dict(zip(lines[0].split(","), lines[-1].split(","))) if len(lines) > 1 else {}
    except OSError:
        return {}


def monitor(lock, stop, every):
    while not stop.wait(every):
        with lock:
            items = list(RUNNING.items())
        for name, (path, total, t0) in items:
            r = last_row(path)
            if not r:
                print(f"  ... {name}: starting ({time.time() - t0:.0f}s)", flush=True)
                continue
            step = int(float(r["step"]))
            val = (f"val_acc {float(r['val_acc']):.1f}%" if r.get("val_acc") not in ("", "nan")
                   else f"val_loss {float(r['val_loss']):.4g}")
            print(f"  ... {name}: step {step}/{total} ({100 * step / total:.0f}%), {val}, "
                  f"{time.time() - t0:.0f}s", flush=True)


def worker(jobs, device, threads, results, lock, total):
    while True:
        try:
            name, out_dir, argv = jobs.get_nowait()
        except queue.Empty:
            return
        os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
        log = os.path.join(out_dir, "logs", f"{name}.log")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        if threads:
            env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(threads)
        t0 = time.time()
        with lock:
            RUNNING[name] = (os.path.join(out_dir, name, "metrics.csv"), int(argv[argv.index("--steps") + 1]), t0)
            print(f"[start] {name} on {device}", flush=True)
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.call([sys.executable, "-m", "grokbench.train", *argv, "--device", device],
                                 cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
        with lock:
            RUNNING.pop(name, None)
            results.append((name, rc))
            print(f"[{'ok' if rc == 0 else 'FAIL'}] {len(results)}/{total} {name} ({time.time() - t0:.0f}s)"
                  + ("" if rc == 0 else f"  log: {log}"), flush=True)


def run_jobs(todo, a):
    jobs = queue.Queue()
    for j in todo:
        jobs.put(j)
    results, lock, stop = [], threading.Lock(), threading.Event()
    workers = [threading.Thread(target=worker, args=(jobs, dev, a.threads, results, lock, len(todo)))
               for dev in a.devices for _ in range(a.jobs_per_device)]
    if a.progress > 0:
        threading.Thread(target=monitor, args=(lock, stop, a.progress), daemon=True).start()
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    stop.set()
    failed = [n for n, rc in results if rc]
    print(f"done: {len(results) - len(failed)} ok, {len(failed)} failed" + (f": {', '.join(failed)}" if failed else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--op", default="mul", help="modmul: add|sub|mul|div|x2y2|x3xy")
    ap.add_argument("--p", type=int, default=97, help="modmul: prime modulus")
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--devices", nargs="+", default=["cuda:0"])
    ap.add_argument("--jobs_per_device", type=int, default=1)
    ap.add_argument("--steps", type=int, default=None, help="override the budget of every run")
    ap.add_argument("--eval_every", type=int, default=None)
    ap.add_argument("--init_scale", type=float, default=None)
    ap.add_argument("--tune_dir", default=None, help="where the tune_* runs are (default: the task folder)")
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--extra", default="", help="flags added to every run")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads per run")
    ap.add_argument("--progress", type=float, default=60, help="progress report every N seconds (0 = off)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--force", action="store_true", help="rerun finished runs")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    jobs = build_jobs(a)
    def finished(name, out_dir):          # a run stopped with Ctrl+C writes "interrupted": true
        f = os.path.join(out_dir, name, "summary.json")
        return os.path.exists(f) and not json.load(open(f, encoding="utf-8")).get("interrupted")
    todo = [j for j in jobs if a.force or not finished(j[0], j[1])]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to run")
    if a.dry_run:
        for _, _, argv in todo:
            print("python -m grokbench.train " + " ".join(argv))
    elif todo:
        run_jobs(todo, a)


if __name__ == "__main__":
    main()
