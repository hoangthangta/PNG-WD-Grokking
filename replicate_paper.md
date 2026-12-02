# Replicating the paper

All settings are in `scripts/configs.py`. Hardware used: one RTX 3060 Ti (8 GB), three runs in
parallel. The full set is about 1,050 runs.

## Run

```bash
python scripts/run_paper.py paper --devices cuda:0 --jobs 3
```

or one group at a time:

| Group | Paper content |
|---|---|
| `compare` | comparison tables, cross-task summary, validation curves |
| `ablation` | ablation, sensitivity, third phase on MNIST and QM9 |
| `post` | stability after grokking (ModMul, parity) |
| `initscale` | MNIST with init x1, x2, x4 |
| `extra` | ModMul: shape of the decay rise, s1 smoothing |
| `autowd` | automatic Comprehension decay |
| `tables` | all tables and figures (no training) |

Example: `python scripts/run_paper.py compare --devices cuda:0 --jobs 3`.

## Outputs

| Paper item | File |
|---|---|
| Comparison tables | `docs/paper/<task>_compare.md` |
| Parity at 90 % | `docs/paper/parity_t90_compare.md` |
| Ablation | `docs/paper/<task>_ablation.md` |
| Sensitivity | `docs/paper/modmul_sensitivity.md`, `mnist_sensitivity.md` |
| Stability, automatic decay, init scale, decay shape | `docs/paper/extra.md` |
| Gini table | `docs/paper/<task>_gradturn.md` |
| Figures | `figs/` |

## Protocol

- Thresholds: val acc 95 % (ModMul, parity), val loss 1.0 (QM9), and for MNIST 95 % of the final
  val acc of the baseline (84.40 %).
- Budget 50,000 steps (MNIST baseline 100,000). ModMul and parity stop at the threshold.
- Seeds 1-5 (ModMul, MNIST) and 1-10 (QM9, parity). A seed that does not reach the threshold is
  counted at the budget.
- p-values: two-sided Mann-Whitney U against Grokfast-EMA (comparison) or PNG-WD (ablation).

## Expected results

GPU kernels are not bit-exact, so single seeds can move by one evaluation step.

| Task | PNG-WD | Reference |
|---|---|---|
| ModMul, steps to 95 % | 538 ± 39 | Grokfast-EMA 1,104 ± 133 |
| MNIST, steps to 84.40 %, final val acc | 464 ± 104, 91.24 % | Grokfast-EMA 1,528 ± 328, 90.96 % |
| QM9, median steps, min val loss | 740, 0.488 | Grokfast-EMA 32,125, 1.50 |
| Sparse parity, steps to 95 % | 9,337 ± 4,096 | AdamW, WD 7,391 ± 2,697 |
