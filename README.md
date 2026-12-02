# PNG-WD: Phased Norm-Gated Weight Decay for Faster Grokking

Code for the paper "Phased Norm-Gated Weight Decay for Faster Grokking". It contains PNG-WD, the
baselines, the four tasks (ModMul, MNIST, QM9, sparse parity) and the scripts that make the tables
and figures of the paper.

## Install

```bash
pip install -r requirements.txt
python scripts/fetch_data.py      # MNIST and QM9 into ./data
python -m pytest -q tests         # optional
```

## Reproduce the paper

```bash
bash run_paper.sh                  # all runs, then tables and figures
ONLY_TABLES=1 bash run_paper.sh    # tables and figures from existing runs only
```

Tables go to `docs/paper/`, figures to `figs/`. Finished runs are skipped, so the script can be
restarted. Details are in [replicate_paper.md](replicate_paper.md).

A short demo (one seed per task, about 15 minutes on one GPU):

```bash
bash demo.sh
```

## One run

```bash
python -m grokbench.train --task algo --op mul --method png_wd --auto_s1 train_acc --wd_mode coupled \
    --p1_wd 0 --p2_wd 0.01,0.05 --p2_shape exp --p2_len 500 --wd_norm 8 --norm_if_large \
    --threshold 95 --seed 1
```

Each run writes `config.json`, `metrics.csv` and `summary.json` to `runs/<run name>`.
`python -m grokbench.train --help` lists all flags.

## Code

```
grokbench/   train.py (training loop), pngwd.py (PNG-WD), baselines.py, data.py, models.py, results.py
scripts/     configs.py (all settings), run_all.py, run_paper.py, make_tables.py, make_figures.py, paper/
tests/       unit tests
```
