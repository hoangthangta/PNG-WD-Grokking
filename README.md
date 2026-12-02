# PNG-WD: Phased Norm-Gated Weight Decay for Faster Grokking

Code for the paper "Phased Norm-Gated Weight Decay for Faster Grokking". It contains PNG-WD, eleven
baselines, four grokking tasks (ModMul, MNIST, QM9, sparse parity) and the scripts that produce the
tables and figures of the paper.

PNG-WD has three parts:

- Memorization step s1: the first step at which the running training accuracy reaches 99 %
  (regression: the running training loss falls below 1 % of the target variance).
- Phased weight decay: a low decay until s1 (Warm-up), a higher decay after it (Comprehension).
- Norm gate: θ ← θ · (1 − lr · g), g = λ_norm · max(0, ‖θ‖ / (c·ρ) − 1)^p, where ρ is the norm of a
  standard initialization (λ_norm = 8, p = 2, c = 1). The gate turns itself off when the initial norm
  is not above ρ (`--norm_if_large`).

Optional: an automatic Comprehension decay (`--p2_auto`) and a Stabilization phase after
generalization (`--auto_s2 val_acc --p3_lr_scale 0.1`).

## Install

```bash
pip install torch numpy scipy matplotlib torchvision rdkit pytest
python scripts/fetch_data.py         # MNIST and QM9 into ./data
python scripts/check_setup.py        # environment check, unit tests, every method for a few steps
```

`python -m pytest -q tests` runs the unit tests only.

## Reproduce the paper

```bash
bash run_paper.sh                    # all runs, then all tables and figures
ONLY_TABLES=1 bash run_paper.sh      # tables and figures from existing runs only
PY=/path/to/python DEVICE=cuda:0 JOBS=3 bash run_paper.sh
```

Runs go to `runs/`, tables to `docs/paper/` (all of them in `docs/paper/RESULTS.md`), figures to
`figs/`. Finished runs are skipped, so the script can be restarted. The full set is about 1,050
runs (one RTX 3060 Ti, three runs in parallel). See [replicate_paper.md](replicate_paper.md) for
the experiment groups and the expected numbers.

## Demo

```bash
bash demo.sh                         # 5 methods x 4 tasks, one seed each, about 15 min
TASKS="modmul parity" bash demo.sh
```

The demo trains in a temporary folder (deleted at the end) and writes `figs_demo/demo.png`.

## One run

`python -m grokbench.train` trains one model with one method. The commands below are the ones used
in the paper for seed 1 (`run_all.py --dry_run` prints them for any task and seed). Each task has a
common part `C`; the method flags follow it.

### ModMul (Transformer, x·y mod 97, standard init)

```bash
C="--task algo --op mul --p 97 --arch transformer --init_scale 1.0 --steps 50000 \
   --eval_every 25 --eval_dense_every 10 --eval_dense_until 3000 --threshold 95 --stop_after 0 \
   --seed 1 --out_dir runs/modmul_mul"

python -m grokbench.train $C --run_name transformer_png_wd_s1 --method png_wd --auto_s1 train_acc \
    --wd_mode coupled --p1_wd 0 --p2_wd 0.01,0.05 --p2_shape exp --p2_len 500 \
    --wd_norm 8 --norm_power 2 --norm_if_large
python -m grokbench.train $C --run_name transformer_baseline_s1 --wd 0
python -m grokbench.train $C --run_name transformer_wd_only_s1 --optimizer adamw --wd 1.0
python -m grokbench.train $C --run_name transformer_grokfast_ma_s1 --method ma --window 100 --lamb 5.0 --wd 0.01
python -m grokbench.train $C --run_name transformer_grokfast_ema_s1 --method ema --alpha 0.98 --lamb 2.0 --wd 0.005
python -m grokbench.train $C --run_name transformer_orthograd_s1 --orthograd --wd 0
python -m grokbench.train $C --run_name transformer_cvadamw_s1 --optimizer adamw --method cvadamw --cv_mode kappa --wd 0.1
python -m grokbench.train $C --run_name transformer_cvadamw_z_s1 --optimizer adamw --method cvadamw --cv_mode zscore --wd 0.1
python -m grokbench.train $C --run_name transformer_cw_s100_l2000_s1 --optimizer adamw --method window --wd 1.0 \
    --win_start 100 --win_len 2000
python -m grokbench.train $C --run_name transformer_normproj_s1 --method normproj --norm_c 1.0 --wd 0
python -m grokbench.train $C --run_name transformer_cpr_s1 --optimizer adamw --method cpr --cpr_kappa ws --cpr_ws 1000
python -m grokbench.train $C --run_name transformer_cpr_std_s1 --optimizer adamw --method cpr --cpr_kappa standard
```

### MNIST (MLP 784-200-200-10, init ×8)

```bash
C="--task mnist --arch mlp --init_scale 8.0 --steps 50000 --eval_every 250 \
   --eval_dense_every 10 --eval_dense_until 5000 --threshold 85 --seed 1 --out_dir runs/mnist"

python -m grokbench.train $C --run_name mlp_png_wd_s1 --method png_wd --auto_s1 train_acc \
    --p1_wd 0.01 --p2_wd 0.01 --wd_norm 8 --norm_power 2 --norm_if_large
python -m grokbench.train $C --run_name mlp_baseline_s1 --wd 0.01 --steps 100000
python -m grokbench.train $C --run_name mlp_wd_only_s1 --wd 2.0
python -m grokbench.train $C --run_name mlp_grokfast_ma_s1 --method ma --window 100 --lamb 0.1 --wd 2.0
python -m grokbench.train $C --run_name mlp_grokfast_ema_s1 --method ema --alpha 0.8 --lamb 0.1 --wd 2.0
python -m grokbench.train $C --run_name mlp_orthograd_s1 --orthograd --wd 0
python -m grokbench.train $C --run_name mlp_cvadamw_s1 --optimizer adamw --method cvadamw --cv_mode kappa --wd 0.1
python -m grokbench.train $C --run_name mlp_cvadamw_z_s1 --optimizer adamw --method cvadamw --cv_mode zscore --wd 0.1
python -m grokbench.train $C --run_name mlp_cw_s1000_l10000_s1 --method window --wd 2.0 --win_start 1000 --win_len 10000
python -m grokbench.train $C --run_name mlp_normproj_s1 --method normproj --norm_c 1.0 --wd 0.01
python -m grokbench.train $C --run_name mlp_cpr_s1 --optimizer adamw --method cpr --cpr_kappa ws --cpr_ws 1000
python -m grokbench.train $C --run_name mlp_cpr_std_s1 --optimizer adamw --method cpr --cpr_kappa standard
python -m grokbench.train $C --run_name mlp_std_init_s1 --wd 0.01 --init_scale 1
```

The baseline runs 100,000 steps because its final accuracy defines the MNIST threshold. The tables
use 95 % of that accuracy (84.40 %) instead of the 85 % stored in each run
(`make_tables.py --rel 0.95 --rel_ref baseline`).

### QM9 (NNConv, first 100 molecules, init ×3)

```bash
C="--task qm9 --arch nnconv --init_scale 3.0 --steps 50000 --eval_every 250 \
   --eval_dense_every 10 --eval_dense_until 5000 --loss_threshold 1.0 --seed 1 --out_dir runs/qm9"

python -m grokbench.train $C --run_name nnconv_png_wd_s1 --method png_wd --auto_s1 train_loss \
    --gate_r2 0.99 --p1_wd 0 --p2_wd 0.01 --wd_norm 8 --norm_power 2 --norm_if_large
python -m grokbench.train $C --run_name nnconv_baseline_s1 --wd 0
python -m grokbench.train $C --run_name nnconv_wd_only_s1 --wd 0.01
python -m grokbench.train $C --run_name nnconv_grokfast_ma_s1 --method ma --window 100 --lamb 1.0 --wd 0.01
python -m grokbench.train $C --run_name nnconv_grokfast_ema_s1 --method ema --alpha 0.9 --lamb 1.0 --wd 0.01
python -m grokbench.train $C --run_name nnconv_orthograd_s1 --orthograd --wd 0
python -m grokbench.train $C --run_name nnconv_cvadamw_s1 --optimizer adamw --method cvadamw --cv_mode kappa \
    --wd 0.1 --gate_r2 0.99 --cv_wd_max 1.0
python -m grokbench.train $C --run_name nnconv_cvadamw_z_s1 --optimizer adamw --method cvadamw --cv_mode zscore \
    --wd 0.1 --gate_r2 0.99
python -m grokbench.train $C --run_name nnconv_cw_paper_s1 --method window --wd 0.01 \
    --win_start_frac 0.1 --win_end_frac 0.6
python -m grokbench.train $C --run_name nnconv_normproj_s1 --method normproj --norm_c 1.0 --wd 0
python -m grokbench.train $C --run_name nnconv_cpr_s1 --optimizer adamw --method cpr --cpr_kappa ws --cpr_ws 1000
python -m grokbench.train $C --run_name nnconv_cpr_std_s1 --optimizer adamw --method cpr --cpr_kappa standard
python -m grokbench.train $C --run_name nnconv_std_init_s1 --wd 0 --init_scale 1
```

### Sparse parity (MLP, 43 bits, parity of 3, standard init)

```bash
C="--task sparse_parity --arch mlp --init_scale 1.0 --steps 50000 --eval_every 100 \
   --eval_dense_every 10 --eval_dense_until 5000 --threshold 95 --stop_after 0 --seed 1 --out_dir runs/parity"

python -m grokbench.train $C --run_name mlp_png_wd_s1 --method png_wd --auto_s1 train_acc \
    --p1_wd 0 --p2_wd 0.1,1.0 --p2_shape exp --p2_len 2000 --wd_norm 8 --norm_power 2 --norm_if_large
python -m grokbench.train $C --run_name mlp_baseline_s1 --wd 0
python -m grokbench.train $C --run_name mlp_wd_only_s1 --wd 1.0
python -m grokbench.train $C --run_name mlp_grokfast_ma_s1 --method ma --window 100 --lamb 5.0 --wd 0.1
python -m grokbench.train $C --run_name mlp_grokfast_ema_s1 --method ema --alpha 0.98 --lamb 2.0 --wd 0.1
python -m grokbench.train $C --run_name mlp_orthograd_s1 --orthograd --wd 0
python -m grokbench.train $C --run_name mlp_cvadamw_s1 --optimizer adamw --method cvadamw --cv_mode kappa --wd 0.1
python -m grokbench.train $C --run_name mlp_cvadamw_z_s1 --optimizer adamw --method cvadamw --cv_mode zscore --wd 0.1
python -m grokbench.train $C --run_name mlp_cw_paper_s1 --method window --wd 1.0 --win_start_frac 0.1 --win_end_frac 0.6
python -m grokbench.train $C --run_name mlp_normproj_s1 --method normproj --norm_c 1.0 --wd 0
python -m grokbench.train $C --run_name mlp_cpr_s1 --optimizer adamw --method cpr --cpr_kappa ws --cpr_ws 1000
python -m grokbench.train $C --run_name mlp_cpr_std_s1 --optimizer adamw --method cpr --cpr_kappa standard
```

Critical Windows is run with six window placements plus the published window `[0.1T, 0.6T]`, and
the best one is reported; all placements are in `scripts/configs.py`. The commands above show the
best placement on each task.

### PNG-WD options

```bash
# Stabilization phase: LR x0.1 once val acc >= 95 % on two evaluations; continue 5,000 steps after the threshold
python -m grokbench.train $C --method png_wd --auto_s1 train_acc --wd_mode coupled \
    --p1_wd 0 --p2_wd 0.01,0.05 --p2_shape exp --p2_len 500 --wd_norm 8 --norm_power 2 --norm_if_large \
    --auto_s2 val_acc --p3_wd 0.05 --p3_lr_scale 0.1 --stop_after 5000      # with C of ModMul

# automatic Comprehension decay, start value 0.04
python -m grokbench.train $C --method png_wd --auto_s1 train_acc --wd_mode coupled \
    --p1_wd 0 --p2_wd 0.04 --p2_shape exp --p2_len 500 --wd_norm 8 --norm_power 2 --norm_if_large \
    --p2_auto                                                                    # with C of ModMul
```

| Flag | Meaning |
|---|---|
| `--auto_s1 train_acc` / `train_loss` | detect s1 from the running train accuracy (`--gate_acc`, default 99) or loss (`--gate_r2 0.99`) |
| `--p1_wd`, `--p2_wd a[,b]` | Warm-up and Comprehension decay; `a,b` rises from a to b |
| `--p2_shape`, `--p2_len` | shape (const, linear, exp, cosine) and length of the rise |
| `--wd_mode coupled` | L2 term added to the gradient (Adam); default decoupled (AdamW) |
| `--wd_norm`, `--norm_power`, `--norm_c` | gate strength λ_norm, power p, threshold factor c |
| `--norm_if_large` | gate off when the initial norm is not above the standard-init norm |
| `--p2_auto` | automatic Comprehension decay (x1.2 every 50 steps until the train loss doubles) |
| `--auto_s2`, `--p3_wd`, `--p3_lr_scale` | Stabilization phase after s2 |

`python -m grokbench.train --help` lists all flags.

### Output of a run

Each run writes to `<out_dir>/<run_name>/`:

- `config.json`: all settings
- `metrics.csv`: one row per evaluation (phase, weight decay, weight norm and norm ratio, gradient
  Gini, CV and top-10 % share, train and val loss and accuracy, time)
- `summary.json`: steps to threshold, best and final val accuracy, minimum val loss, turning steps
  s1 and s2, run time

## Many runs and tables

```bash
python scripts/run_all.py --task mnist --methods png_wd grokfast_ema --seeds 1 2 3 --jobs_per_device 3
python scripts/run_all.py --task parity --methods paper_ablation            # ablation variants
python scripts/run_all.py --task modmul --dry_run                           # print the commands
python scripts/make_tables.py compare runs/mnist --task mnist --rel 0.95 --rel_ref baseline
python scripts/make_tables.py compare runs/qm9 --task qm9 --le 1.0
python scripts/make_figures.py dynamics runs/mnist --task mnist
```

Task names for `run_all.py`: `modmul`, `mnist`, `qm9`, `parity`. Method names: `baseline`,
`wd_only`, `grokfast_ma`, `grokfast_ema`, `orthograd`, `cvadamw`, `cvadamw_z`, `normproj`, `cpr`,
`cpr_std`, `std_init`, `png_wd`, and the groups `critical_window`, `ablation`, `sensitivity`,
`paper_ablation`, `post`.

## Tasks

| Task | Data | Model | Training | Threshold |
|---|---|---|---|---|
| ModMul | x·y mod 97, 9,312 pairs, 50/50 | Transformer, 2 layers, width 128, 4 heads | CE, Adam (β2 0.98), lr 1e-3, batch 512 | val acc 95 % |
| MNIST | first 1,000 training images, 10,000 test | MLP 784-200-200-10, init ×8 | MSE, AdamW, lr 1e-3, batch 200 | val acc 84.40 % |
| QM9 | first 100 molecules, 50/50, polarizability α | 2 NNConv layers, sum pooling, MLP head, init ×3 | MSE, AdamW, lr 1e-3, batch 32 | val loss 1.0 |
| Sparse parity | 2,000 strings of 43 bits, parity of 3 | MLP 43-200-200-2 | CE, AdamW (β2 0.98), lr 1e-3, full batch | val acc 95 % |

## Code

```
grokbench/
  train.py        flags, method construction, training loop
  pngwd.py        PNG-WD: phases, online s1/s2, norm gate, automatic decay
  baselines.py    baselines (Grokfast, CvAdamW, CPR, Critical Windows, constrained norm)
  data.py         datasets
  models.py       Transformer, MLP, NNConv
  losses.py       cross-entropy, MSE, StableMax
  metrics.py      norms and gradient statistics
  results.py      reading runs, steps to threshold, statistics
scripts/
  configs.py      all settings of all experiments
  run_all.py      one task: methods x seeds in parallel
  run_paper.py    all experiments of the paper, by group
  make_tables.py  tables -> docs/paper/
  make_figures.py figures -> figs/
  paper/          figures and extra tables of the paper
  fetch_data.py, check_setup.py, verify_baselines.py
tests/            unit tests
```

A method is a subclass of `Method` in `baselines.py`. The training loop calls

```python
loss.backward()
info = method.before_step(step, batch)   # change gradients, weight decay or weights
optimizer.step()
info |= method.after_step(step)          # change the weights after the step
method.on_eval(step, row)                # after each evaluation
```

To add a method, subclass `Method`, add it to `build_method` in `train.py` and add its flags to
`METHODS` in `scripts/configs.py`.
