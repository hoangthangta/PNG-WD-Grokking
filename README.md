# GrokBench: PNG-WD and grokking baselines

Code of the paper "Phased Norm-Gated Weight Decay for Faster Grokking". It contains PNG-WD, eleven
baselines, four grokking tasks and the scripts that produce every table and figure of the paper.

PNG-WD controls weight decay in two ways:

- **Phases** decide when to decay. Warm-up runs until the model has memorised the training set (step
  s1, detected online from the running training accuracy or loss); Comprehension then raises the
  decay. An optional Stabilization phase lowers the learning rate after generalization.
- **The norm gate** removes an excess weight norm. Before each step,
  θ ← θ·(1 − lr·g) with g = λ_norm·max(0, ‖θ‖/(c·ρ) − 1)^p, where ρ is the norm of a standard
  initialisation (λ_norm = 8, p = 2, c = 1). With `--norm_if_large` the gate switches itself off when
  the initial norm is not above ρ.
- **Optional automatic decay** (`--p2_auto`): the Comprehension decay is raised step by step until
  the training loss responds, then held.

## Install

```bash
pip install -r requirements.txt          # torch, numpy, matplotlib, scipy
pip install torchvision rdkit            # MNIST; QM9 molecular graphs
python scripts/fetch_data.py             # MNIST and QM9 into ./data
python scripts/check_setup.py            # environment, unit tests, every method for a few steps
```

## Replicate the paper

```bash
python scripts/run_paper.py paper --devices cuda:0 --jobs 3
```

This trains every model of the paper (about 1,050 runs) and writes the tables to `docs/paper/` and
the figures to `figs/`. Finished runs are skipped, so the command can be restarted at any time.
[replicate_paper.md](replicate_paper.md) lists each experiment group, its runs, its output files,
the run times and the expected numbers.

## One run

```bash
python -m grokbench.train --task algo --op mul --method png_wd --auto_s1 train_acc --wd_mode coupled \
    --p1_wd 0 --p2_wd 0.01,0.05 --p2_shape exp --p2_len 500 --wd_norm 8 --norm_if_large \
    --threshold 95 --stop_after 0 --seed 1
```

Each run writes `config.json`, `metrics.csv` (one row per evaluation) and `summary.json` into
`runs/<run name>`. `python -m grokbench.train --help` lists every flag.

## Tasks

| Task | Data | Model | Training | Threshold |
|---|---|---|---|---|
| ModMul | x·y mod 97, 9,312 pairs, 50/50 | decoder Transformer, 2 layers, width 128, 4 heads | CE, Adam (β₂ 0.98), lr 1e-3, batch 512 | val acc 95 % |
| MNIST | first 1,000 training images, 10,000 test | MLP 784-200-200-10, init ×8 | MSE, AdamW (WD 0.01), batch 200 | val acc 84.40 % |
| QM9 | first 100 molecules, 50/50, polarizability α | 2 NNConv layers, sum pooling, MLP head, init ×3 | MSE, AdamW, batch 32 | val loss 1.0 |
| Sparse parity | 2,000 strings of 43 bits, parity of 3 | MLP 43-200-200-2 | CE, AdamW, full batch | val acc 95 % |

## Methods

| Name | Method |
|---|---|
| `baseline` | optimizer of the original Grokfast setting |
| `wd_only` | AdamW with a large constant weight decay |
| `grokfast_ma`, `grokfast_ema` | Grokfast (Lee et al., 2024) |
| `orthograd` | ⊥Grad (Prieto et al., 2025) |
| `cvadamw`, `cvadamw_z` | CvAdamW (Pandev, 2026), kappa and z-score forms |
| `cw_*` | Critical Windows (Ali, 2026), several window placements |
| `normproj` | constrained norm (Liu et al., 2023) |
| `cpr`, `cpr_std` | CPR (Franke et al., 2024), Kappa-WS and standard-init bound |
| `std_init` | MNIST and QM9 from a standard initialisation (oracle) |
| `png_wd` | PNG-WD |

`stablemax` and `orthograd_wd` are also implemented but not reported in the paper. The settings of
every method are in `scripts/configs.py`; `python scripts/verify_baselines.py` checks them against
the reference code and writes `docs/verification_report.md`.

PNG-WD per task:

| Task | Warm-up → Comprehension decay | s1 signal | Norm gate |
|---|---|---|---|
| ModMul | 0 → 0.01 rising to 0.05 (exp, 500 steps), coupled L2 with Adam | train acc ≥ 99 % | off (init ×1) |
| MNIST | 0.01 → 0.01 | train acc ≥ 99 % | on (init ×8) |
| QM9 | 0 → 0.01 | train loss ≤ 0.01·Var(y) | on (init ×3) |
| Sparse parity | 0 → 0.1 rising to 1.0 (exp, 2,000 steps) | train acc ≥ 99 % | off (init ×1) |

## Code map

```
grokbench/           one training run
  train.py           flags, method construction, training loop
  pngwd.py           PNG-WD: phases, online s1/s2, norm gate, automatic decay
  baselines.py       method interface and the baselines
  data.py  models.py  losses.py  metrics.py
  results.py         reading runs, steps to threshold, statistics
scripts/             many runs
  configs.py         every setting of every experiment
  run_all.py         one task: runs methods x seeds in parallel, skips finished runs
  run_paper.py       every experiment of the paper, group by group
  make_tables.py     comparison, ablation and sensitivity tables -> docs/paper/
  make_figures.py    training dynamics and other figures -> figs/
  paper/             the paper's own figures and the tables of the extra experiments
  fetch_data.py  check_setup.py  verify_baselines.py
tests/               python -m pytest -q tests
docs/                design notes, verification report, generated tables
legacy/              preliminary studies with the earlier method name WD-EMA (not used)
```

A method is a subclass of `Method` (`baselines.py`) with hooks called by the training loop:

```python
loss.backward()
info = method.before_step(step, batch)     # change gradients, weight decay or weights
optimizer.step()
info |= method.after_step(step)            # change the weights after the step
method.on_eval(step, row)                  # after each evaluation
```

To add a method, subclass `Method`, add it to `build_method` in `train.py` and give it flags in
`configs.METHODS`.
