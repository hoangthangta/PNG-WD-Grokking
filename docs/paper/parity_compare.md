| Method | Grokked | Steps to threshold | Median | Best seed | Speed-up | 95% CI of steps | p (steps) | Time to thr. (s) | ms/step |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0/10 | > 50000 | 50000 | -- | -- | [50000, 50000] | 0.002 | -- | 3.12 ± 0.06 |
| AdamW, WD | 10/10 | 7391 ± 2697 | 8450 | 3930 | 4.61x | [5786, 8914] | <0.001 | 23.7 ± 5.7 | 3.38 ± 0.54 |
| Grokfast-MA | 10/10 | 14394 ± 4297 | 15750 | 3540 | 2.37x | [11536, 16520] | <0.001 | 274.4 ± 122.1 | 19.31 ± 6.20 |
| Grokfast-EMA | 7/10 | 34086 ± 8780 | 39900 | 24100 | 1.00x | [32460, 44840] | -- | 125.7 ± 30.4 | 3.72 ± 0.13 |
| ⊥Grad | 10/10 | 666 ± 83 | 635 | 570 | 51.18x | [620, 716] | <0.001 | 6.1 ± 0.6 | 9.18 ± 0.92 |
| CvAdamW (kappa) | 10/10 | 12970 ± 4310 | 11700 | 7900 | 2.63x | [10610, 15650] | <0.001 | 60.3 ± 14.5 | 4.84 ± 1.16 |
| CvAdamW (z-score) | 8/10 | 34662 ± 7291 | 37200 | 25600 | 0.98x | [32410, 43000] | 0.849 | 143.6 ± 29.0 | 4.13 ± 0.19 |
| Critical Windows (best: paper) | 10/10 | 10830 ± 2973 | 9700 | 8700 | 3.15x | [9320, 12720] | <0.001 | 33.1 ± 8.9 | 3.07 ± 0.24 |
| Constrained norm (Omnigrok) | 0/10 | > 50000 | 50000 | -- | -- | [50000, 50000] | 0.002 | -- | 3.88 ± 0.11 |
| CPR (Kappa-WS) | 3/10 | 43733 ± 2673 | 50000 | 41900 | 0.78x | [46070, 50000] | 0.029 | 175.6 ± 14.3 | 4.02 ± 0.08 |
| CPR (standard-init bound) | 0/10 | > 50000 | 50000 | -- | -- | [50000, 50000] | 0.002 | -- | 4.49 ± 0.25 |
| PNG-WD | 10/10 | 9337 ± 4096 | 9050 | 4280 | 3.65x | [7016, 11798] | <0.001 | 84.6 ± 30.9 | 9.54 ± 1.90 |

Threshold: threshold stored in each run. Steps: mean ± std over the seeds that reach the threshold; median over all seeds (non-reaching seeds counted at their budget); best seed: fewest steps of one seed. CI: bootstrap 95 % interval of the censored steps. p: two-sided Mann-Whitney U against Grokfast-EMA. Times: optimisation only (no evaluation), same GPU.
