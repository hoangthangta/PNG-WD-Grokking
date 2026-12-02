# Ablation and sensitivity

Each ablation run changes one thing in PNG-WD; each sensitivity run changes one setting. Definitions
are in `scripts/configs.py` (`ablation`, `sensitivity`).

```bash
python scripts/run_paper.py ablation
python scripts/make_tables.py ablation runs/mnist --task mnist --rel 0.95 --rel_ref baseline
```

## Ablation

| Run | Change |
|---|---|
| `abl_no_norm` | no norm gate |
| `abl_no_phases` | one constant decay from step 1 |
| `abl_plus_ema` | Grokfast-EMA added in the Comprehension phase |
| `abl_no_warmup_wd` | Comprehension decay from step 1 |
| `abl_no_wd_raise` | decay not raised after s1 |
| `abl_third_phase`, `abl_third_wd_x*` | third phase after s2: LR x0.1, or WD x k |
| `abl_s1_min` | s1 not before step 500 |
| `abl_s1_fixed_x*` | s1 fixed at k x the online s1 |
| `abl_gate_always` | gate on with a standard init |
| `abl_fresh_ref` | reference norm from a fresh default init |
| `abl_ref_at_s1` | reference norm = norm at s1 |
| `abl_norm_in_optimizer_wd` | gate term added to the optimizer WD |
| `abl_adam` | Adam instead of AdamW |

Variants that change nothing on a task are not run. Changes are computed on the mean of the
censored steps, with a two-sided Mann-Whitney U test against PNG-WD.

## Sensitivity

| Setting | Values (default in bold) |
|---|---|
| λ_norm x p | {2, 4, **8**, 16} x {1, **2**, 3} |
| c | 0.8, **1**, 1.2, 1.5 |
| s1 threshold | 90, 95, **99**, 99.9 % |
| Comprehension decay | x0.25, **x1**, x4 |
