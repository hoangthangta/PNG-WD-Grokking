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

## Repository Structure

```
Grokbench/
│
├── data/                           # MNIST and QM9 (scripts/fetch_data.py)
│
├── grokbench/
│   ├── train.py                    # flags, method construction, training loop
│   ├── pngwd.py                    # PNG-WD: phases, online s1/s2, norm gate, automatic decay
│   ├── baselines.py                # Grokfast, CvAdamW, CPR, Critical Windows, constrained norm
│   ├── data.py                     # ModMul, sparse parity, MNIST, QM9
│   ├── models.py                   # Transformer, MLP, NNConv
│   ├── losses.py                   # cross-entropy, MSE, StableMax
│   ├── metrics.py                  # weight norm, gradient statistics
│   └── results.py                  # reading runs, steps to threshold, statistics
│
├── scripts/
│   ├── configs.py                  # settings of all experiments
│   ├── run_all.py                  # one task: methods x seeds in parallel
│   ├── run_paper.py                # all experiments of the paper, by group
│   ├── make_tables.py              # tables -> docs/paper/
│   ├── make_figures.py             # figures -> figs/
│   ├── paper/                      # figures and extra tables of the paper
│   ├── fetch_data.py               # download MNIST and QM9
│   ├── check_setup.py              # environment check
│   └── verify_baselines.py         # checks against the reference code
│
├── tests/                          # unit tests
├── docs/                           # notes and generated tables (docs/paper/)
├── figs/                           # figures of the paper
│
├── run_paper.sh                    # all experiments, tables and figures
├── demo.sh                         # short demo on the four tasks
├── replicate_paper.md
├── requirements.txt
├── README.md
└── ...
```

## Install

Tested with Python 3.12 and the versions in `requirements.txt`:

| Package | Version |
|---|---|
| torch | 2.9.1 |
| torchvision | 0.24.1 (MNIST) |
| numpy | 2.3.5 |
| scipy | 1.17.1 |
| matplotlib | 3.10.1 |
| rdkit | 2026.9.2 (QM9 molecular graphs) |
| pytest | 7.4 or later (unit tests) |

Install PyTorch for your CUDA version first (see pytorch.org), then:

```bash
pip install -r requirements.txt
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
`figs/`. Finished runs are skipped, so the script can be restarted. The full set is about 1,100
runs (one RTX 3060 Ti, three runs in parallel). See [replicate_paper.md](replicate_paper.md) for
the experiment groups and the expected numbers.

## Tables of the Paper

The tables are computed from the runs in `runs/`; no training is needed if the runs exist.

```bash
python scripts/run_paper.py tables   # all tables and figures
ONLY_TABLES=1 bash run_paper.sh      # same, and collects all tables in docs/paper/RESULTS.md
```

One table at a time:

```bash
# comparison tables (Tables ModMul, MNIST, QM9, Sparse parity; the summary table takes their medians)
python scripts/make_tables.py compare runs/modmul_mul --task modmul
python scripts/make_tables.py compare runs/mnist --task mnist --rel 0.95 --rel_ref baseline
python scripts/make_tables.py compare runs/qm9 --task qm9 --le 1.0
python scripts/make_tables.py compare runs/parity --task parity
python scripts/make_tables.py compare runs/parity --task parity --ge 90 --name parity_t90   # parity at 90 %

# ablation, third phase (MNIST, QM9) and sensitivity (ModMul, MNIST gate grid)
python scripts/make_tables.py ablation runs/modmul_mul --task modmul
python scripts/make_tables.py ablation runs/mnist --task mnist --rel 0.95 --rel_ref baseline
python scripts/make_tables.py ablation runs/qm9 --task qm9 --le 1.0
python scripts/make_tables.py ablation runs/parity --task parity

# stability after grokking, automatic decay, init scale, shape of the decay rise
python scripts/paper/extra_tables.py runs docs/paper/extra.md

# Gini table and Spearman correlations (printed on screen)
python scripts/paper/fig_gradients.py runs figs
```

| Paper table | File |
|---|---|
| ModMul, MNIST, QM9, Sparse parity | `docs/paper/<task>_compare.md` |
| Cross-task summary | median and seeds columns of `docs/paper/<task>_compare.md` |
| Sparse parity at 90 % | `docs/paper/parity_t90_compare.md` |
| Ablation | `docs/paper/<task>_ablation.md` |
| Third phase on MNIST and QM9 | `phase 3` rows of `docs/paper/mnist_ablation.md`, `docs/paper/qm9_ablation.md` |
| Sensitivity on ModMul | `docs/paper/modmul_sensitivity.md` and the first section of `docs/paper/extra.md` |
| Gate settings on MNIST | `docs/paper/mnist_sensitivity.md` |
| Automatic Comprehension decay | `docs/paper/extra.md`, section "Automatic Comprehension decay" |
| Stability after grokking | `docs/paper/extra.md`, section "Stability after grokking" |
| Gini coefficient before generalization | output of `fig_gradients.py`; `figs/grad_turning.csv` per run |

Each table is written as Markdown (`.md`) and LaTeX (`.tex`).

## Figures of the Paper

```bash
python scripts/paper/fig_teaser.py runs figs          # Figure 1: teaser (a, b, c)
python scripts/paper/fig_curves_method.py runs figs   # method figure and validation curves
python scripts/paper/fig_results.py runs figs         # steps to threshold per seed, all methods and tasks
python scripts/paper/fig_initscale.py runs figs       # initialization scale
python scripts/paper/fig_gradients.py runs figs       # gradient inequality

python scripts/make_figures.py dynamics runs/modmul_mul --task modmul --methods png_wd --narrow --out figs/modmul_dynamics.pdf
python scripts/make_figures.py dynamics runs/mnist --task mnist --methods png_wd --narrow --out figs/mnist_dynamics.pdf
python scripts/make_figures.py dynamics runs/qm9 --task qm9 --methods png_wd --out figs/qm9_dynamics.pdf
python scripts/make_figures.py dynamics runs/parity --task parity --methods png_wd --out figs/parity_dynamics.pdf
```

| Paper figure | File |
|---|---|
| Teaser | `figs/fig_teaser.pdf` |
| Method | `figs/fig_method.pdf` |
| Validation curves | `figs/fig_curves.pdf` |
| Steps per seed (all methods) | `figs/fig_results.pdf` |
| Initialization scale | `figs/fig_initscale.pdf` |
| Gradient inequality | `figs/fig_gradients.pdf` |
| Training dynamics | `figs/<task>_dynamics.pdf` (`--narrow`: half-height version used for ModMul and MNIST) |

Every figure is also saved as `.png`. `fig_teaser.py` prints the median steps and seeds behind
panel (c), which are the same as in the cross-task summary table.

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

## Common Parameters

`grokbench/train.py` supports the parameters below. A default marked "task" comes from the original
Grokfast script of the task (`TASK_DEFAULTS` in `train.py`).

Task and data

* `--task`: Task: `algo` (ModMul), `mnist`, `qm9` or `sparse_parity`. Default: `algo`.
* `--op`: Operation of the algorithmic task: `add`, `sub`, `mul`, `div`, `x2y2` or `x3xy`. Default: `mul`.
* `--p`: Modulus. Default: `97`.
* `--train_frac`: Training fraction of the algorithmic task. Default: task (`0.5`).
* `--parity_k`, `--parity_noise`, `--parity_samples`: Parity bits, noise bits and number of strings. Default: `3`, `40`, `2000`.
* `--n_train`: MNIST training subset size. Default: `1000`.
* `--qm9_size`: Number of QM9 molecules. Default: `100`.
* `--data_root`: Data folder. Default: `./data`.
* `--data_seed`: Seed of the data split. Default: `0`.
* `--synthetic`: Random data with the MNIST/QM9 shapes, for offline tests.

Model and optimization

* `--arch`: Model: `transformer`, `mlp`, `nnconv` or `auto` (task default). Default: `auto`.
* `--dim`, `--num_layers`, `--num_heads`: Transformer width, layers and heads. Default: `128`, `2`, `4`.
* `--hidden`: Hidden layers of the MLP. Default: `200 200`.
* `--init_scale`: Multiplier of the initial weights. Default: task (MNIST `8`, QM9 `3`, others `1`).
* `--loss`: Loss: `ce`, `mse` or `stablemax`. Default: task.
* `--optimizer`: Optimizer: `adam`, `adamw` or `sgd`. Default: task (ModMul `adam`, others `adamw`).
* `--lr`: Learning rate. Default: task (`1e-3`).
* `--beta1`, `--beta2`: Adam betas. Default: `0.9`, task (`0.98` for ModMul and parity, `0.999` for MNIST and QM9).
* `--batch_size`: Batch size; `0` or less means full batch. Default: task (ModMul `512`, MNIST `200`, QM9 `32`, parity full batch).
* `--warmup_steps`: Linear learning-rate warm-up. Default: task (`10` for ModMul and parity, `0` for MNIST and QM9).
* `--wd`: Constant weight decay (Critical Windows: inside the window; CvAdamW: base value). Default: task.
* `--steps`: Step budget. Default: task.
* `--seed`: Random seed. Default: `0`.
* `--device`: `cuda:0`, `cuda` or `cpu`. Default: `cuda` if available.

Evaluation and output

* `--eval_every`: Evaluation period. Default: `100`.
* `--eval_dense_every`, `--eval_dense_until`: Denser evaluation period at the start and its last step. Default: `0` (off).
* `--threshold`: Val accuracy (%) that counts as reaching the threshold. Default: `95`.
* `--loss_threshold`: Val loss that counts as reaching the threshold (regression). Default: none.
* `--stop_after`: Stop this many steps after the threshold; `-1` never stops. Default: `-1`.
* `--no_grad_metrics`: Skip the gradient statistics at evaluations.
* `--out_dir`: Output folder. Default: `runs`.
* `--run_name`: Run folder name. Default: `<task>_<method>_s<seed>`.

Baselines

* `--method`: `none`, `ma`, `ema`, `window`, `cvadamw`, `cpr`, `normproj` or `png_wd`. Default: `none`.
* `--window`: Grokfast-MA window. Default: `100`.
* `--alpha`, `--lamb`: Grokfast-EMA smoothing and amplification. Default: `0.98`, `2.0`.
* `--orthograd`: Apply the ⊥Grad gradient transform (with any method).
* `--cv_mode`: CvAdamW form: `kappa` or `zscore`. Default: `kappa`.
* `--cv_wd_max`: Cap on the CvAdamW weight decay. Default: none.
* `--win_start`, `--win_len`: Critical Windows start and length in steps. Default: from `--win_start_frac 0.1`, `--win_end_frac 0.6`.
* `--cpr_kappa`: CPR bound: `ws`, `init` or `standard`. Default: `ws`.
* `--cpr_ws`: CPR warm-start steps. Default: `1000`.
* `--gate_acc`: Memorization gate on the running train accuracy (%), used by CvAdamW and PNG-WD. Default: `99`.
* `--gate_r2`: Regression gate: running train loss below `(1 - gate_r2) Var(y)`. Default: none.

PNG-WD

* `--auto_s1`: Detect s1 from the running train accuracy (`train_acc`) or loss (`train_loss`); `none` uses `--s1`. Default: `none`.
* `--s1_beta`: Smoothing of the running value used for s1. Default: `0.9`. The main runs of the paper were made
  before this flag existed; the smoothing was then fixed at 0.9, so their `config.json` has no `s1_beta`.
* `--s1_min_step`: s1 is not detected before this step. Default: `0`.
* `--p1_wd`: Warm-up weight decay. Default: `0`.
* `--p2_wd`: Comprehension weight decay, `a` or `a,b` (rises from a to b). Default: `0`.
* `--p2_shape`: Shape of the rise: `const`, `linear`, `exp` or `cosine`. Default: `const`.
* `--p2_len`: Length of the rise in steps. Default: none.
* `--wd_mode`: `decoupled` (AdamW) or `coupled` (L2 term added to the gradient, for Adam). Default: `decoupled`.
* `--wd_norm`: Gate strength λ_norm; `0` turns the gate off. Default: `0`.
* `--norm_power`: Gate power p. Default: `2`.
* `--norm_c`: Gate threshold factor c (also the radius of constrained norm). Default: `1`.
* `--norm_ref`: Reference norm: `standard_init`, `fresh_init` or `at_s1`. Default: `standard_init`.
* `--norm_if_large`: Turn the gate off when the initial norm is not above the standard-init norm.
* `--p2_auto`: Automatic Comprehension decay, starting from the first `--p2_wd` value.
* `--auto_factor`, `--auto_every`, `--auto_ratio`, `--auto_cap`: Constants of `--p2_auto`. Default: `1.2`, `50`, `2`, `100`.
* `--auto_s2`: Detect s2 from `val_acc` or `val_loss` (Stabilization phase). Default: `none`.
* `--s2_acc`, `--s2_loss`: Level of the s2 condition. Default: `--threshold`, `--loss_threshold`.
* `--s2_hold`: Steps the s2 condition must hold. Default: `0`.
* `--p3_wd`, `--p3_lr_scale`: Weight decay and learning-rate factor of the Stabilization phase. Default: `0`, `1`.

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

## Adding a Method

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
