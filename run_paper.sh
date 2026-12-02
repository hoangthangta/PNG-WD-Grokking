#!/bin/bash
# Run every experiment of the paper, then build and print all tables and figures.
# Run from the GrokBench folder:
#   bash run_paper.sh                 # train everything (skips finished runs), then tables + figures
#   ONLY_TABLES=1 bash run_paper.sh   # no training: rebuild tables + figures from runs/
# Options (environment variables):
#   PY=/path/to/python   interpreter with torch (default: python, else python3)
#   DEVICE=cuda:0        GPU            JOBS=3   runs in parallel on that GPU
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-$(command -v python || command -v python3)}
DEVICE=${DEVICE:-cuda:0}
JOBS=${JOBS:-3}
LOG=logs/run_paper_$(date +%Y%m%d_%H%M%S).log
mkdir -p logs docs/paper figs

echo "python: $PY"
"$PY" -c "import torch, numpy, scipy, matplotlib; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())" \
  || { echo "This python lacks torch/numpy/scipy/matplotlib. Set PY=/path/to/python."; exit 1; }

# 1. Training: compare, ablation, post, initscale, extra, autowd (finished runs are skipped)
if [ "${ONLY_TABLES:-0}" != "1" ]; then
  for g in compare ablation post initscale extra autowd; do
    echo "=== $g ($(date +%H:%M)) ===" | tee -a "$LOG"
    "$PY" scripts/run_paper.py "$g" --devices "$DEVICE" --jobs "$JOBS" 2>&1 | tee -a "$LOG"
  done
fi

# 2. Tables and figures (docs/paper/*.md, figs/*.pdf|png)
echo "=== tables and figures ($(date +%H:%M)) ===" | tee -a "$LOG"
"$PY" scripts/run_paper.py tables 2>&1 | tee docs/paper/all_output.txt | tee -a "$LOG" > /dev/null

# 3. Show the results
show() { [ -f "$1" ] && { echo; echo "################ $1"; cat "$1"; } || echo "(missing: $1)"; }
{
  echo "# Results of the paper ($(date))"
  for t in modmul mnist qm9 parity; do show docs/paper/${t}_compare.md; done
  show docs/paper/parity_t90_compare.md
  for t in modmul mnist qm9 parity; do show docs/paper/${t}_ablation.md; done
  for t in modmul mnist; do show docs/paper/${t}_sensitivity.md; done
  for t in modmul mnist qm9 parity; do show docs/paper/${t}_gradturn.md; done
  show docs/paper/extra.md
  echo; echo "################ Gini table and rank correlations (fig_gradients.py)"
  sed -n '/fig_gradients.py/,/fig_initscale.py/p' docs/paper/all_output.txt | sed '1d;$d'
  echo; echo "################ Figures"
  ls -1 figs/*.pdf
} | tee docs/paper/RESULTS.md

echo
echo "Done. All tables: docs/paper/RESULTS.md   Figures: figs/   Log: $LOG"
