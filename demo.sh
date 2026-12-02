#!/bin/bash
# Demo: five methods on the four tasks, one seed per task, short budget (about 15 min on one GPU).
# Runs go to a temporary folder that is deleted at the end. Output: a table and figs_demo/demo.png.
#   bash demo.sh
#   TASKS="modmul parity" bash demo.sh
#   PY=/path/to/python DEVICE=cuda:0 bash demo.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-$(command -v python || command -v python3)}
DEVICE=${DEVICE:-cuda:0}
TASKS=${TASKS:-"modmul mnist qm9 parity"}
METHODS="baseline normproj orthograd grokfast_ema png_wd"
"$PY" -c "import torch, numpy, matplotlib" || { echo "Set PY=/path/to/python with torch."; exit 1; }
OUT=$(mktemp -d /tmp/pngwd_demo.XXXXXX)
trap 'rm -rf "$OUT"' EXIT

# seed close to the median of PNG-WD in the paper; budget long enough to show which methods fail
declare -A SEED=([modmul]=5 [mnist]=5 [qm9]=9 [parity]=6)
declare -A STEPS=([modmul]=15000 [mnist]=5000 [qm9]=5000 [parity]=15000)
declare -A NOTE=([modmul]="Transformer, x*y mod 97, standard init"
                 [mnist]="MLP, MNIST, init x8 (excess norm)"
                 [qm9]="graph network, QM9, init x3 (excess norm)"
                 [parity]="MLP, 43-bit sparse parity, standard init")

for t in $TASKS; do
  echo; echo "=== $t: ${NOTE[$t]} (seed ${SEED[$t]}, ${STEPS[$t]} steps) ==="
  "$PY" scripts/run_all.py --task "$t" --methods $METHODS --seeds ${SEED[$t]} \
      --steps ${STEPS[$t]} --devices "$DEVICE" --jobs_per_device 3 --out_dir "$OUT"
done

"$PY" - "$OUT" "$TASKS" <<'EOF'
import csv, glob, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, tasks = sys.argv[1], sys.argv[2].split()
folder = {"modmul": "modmul_mul", "mnist": "mnist", "qm9": "qm9", "parity": "parity"}
methods = ["baseline", "normproj", "orthograd", "grokfast_ema", "png_wd"]
names = {"baseline": "Baseline", "normproj": "Constrained norm", "orthograd": "⊥Grad",
         "grokfast_ema": "Grokfast-EMA", "png_wd": "PNG-WD"}
colors = {"baseline": "#999999", "normproj": "#2ca58d", "orthograd": "#7b5ea7",
          "grokfast_ema": "#e8833a", "png_wd": "#d62728"}
# median steps over all seeds in the paper (5 or 10 seeds, 50,000-step budget); None = threshold not reached
paper = {"modmul": [35875, 13400, 1270, 1100, 540], "mnist": [46250, 30, None, 1390, 410],
         "qm9": [None, 295, None, 32125, 740], "parity": [None, None, 635, 39900, 9050]}

def run_dir(t, m):
    d = glob.glob(os.path.join(root, folder[t], f"*_{m}_s*"))
    return d[0] if d else None

res = {}
fig, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 3.5), squeeze=False)
for ax, t in zip(axes[0], tasks):
    for m in methods:
        d = run_dir(t, m)
        if not d or not os.path.exists(os.path.join(d, "summary.json")):
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        res[t, m] = (next(v for k, v in s.items() if k.startswith("steps_to_val")), s["steps_run"])
        rows = list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))
        ax.plot([int(r["step"]) for r in rows], [float(r["val_loss" if t == "qm9" else "val_acc"]) for r in rows],
                color=colors[m], lw=2.2 if m == "png_wd" else 1.2, label=names[m])
    ax.set_title(t); ax.set_xscale("log"); ax.set_xlabel("step"); ax.grid(alpha=0.3)
    ax.set_ylabel("val loss" if t == "qm9" else "val acc (%)")
    if t == "qm9":
        ax.set_yscale("log"); ax.axhline(1.0, color="k", ls=":", lw=0.8)
    else:
        ax.axhline(85 if t == "mnist" else 95, color="k", ls=":", lw=0.8)
axes[0][0].legend(fontsize=7)
os.makedirs("figs_demo", exist_ok=True)
fig.tight_layout(); fig.savefig("figs_demo/demo.png", dpi=150)

def cell(v):
    if v is None:
        return "--"
    hit, budget = v
    return f"{hit:,}" if hit is not None else f"> {budget:,}"
w = 13
print("\nSteps to the threshold (this demo, one seed)")
print(f"{'method':18s}" + "".join(f"{t:>{w}s}" for t in tasks))
for m in methods:
    print(f"{names[m]:18s}" + "".join(f"{cell(res.get((t, m))):>{w}s}" for t in tasks))
print("\nMedian steps in the paper (all seeds, 50,000-step budget; 'fails' = threshold never reached)")
print(f"{'method':18s}" + "".join(f"{t:>{w}s}" for t in tasks))
for i, m in enumerate(methods):
    print(f"{names[m]:18s}" + "".join(f"{(f'{paper[t][i]:,}' if paper[t][i] else 'fails'):>{w}s}" for t in tasks))
print("""
Reading: constrained norm is the fastest where the delay comes from an excess initial norm (MNIST,
QM9) but is slow on ModMul and fails on parity; ⊥Grad is the fastest on parity but fails on MNIST
and QM9. PNG-WD switches its norm gate on only when there is an excess norm and raises the weight
decay at memorization, so it reaches the threshold on every task.
Threshold: val acc 95 % (ModMul, parity), 85 % (MNIST), val loss 1.0 (QM9). Curves: figs_demo/demo.png""")
EOF
