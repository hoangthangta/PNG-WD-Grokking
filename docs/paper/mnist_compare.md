| Method | Grokked | Steps to threshold | Median | Best seed | Speed-up | 95% CI of steps | p (steps) | Final val acc (%) | p (final acc) | Time to thr. (s) | ms/step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 5/5 | 45950 ± 2328 | 46250 | 43500 | 0.03x | [44350, 47800] | 0.012 | 88.84 ± 0.24 | 0.008 | 166.8 ± 16.3 | 3.56 ± 0.34 |
| AdamW, WD | 5/5 | 1508 ± 390 | 1480 | 1180 | 1.01x | [1252, 1830] | 1.000 | 90.97 ± 0.22 | 0.841 | 7.7 ± 2.6 | 4.54 ± 0.70 |
| Grokfast-MA | 5/5 | 1388 ± 302 | 1350 | 1120 | 1.10x | [1186, 1636] | 0.548 | 91.06 ± 0.19 | 0.398 | 34.8 ± 13.2 | 22.74 ± 3.98 |
| Grokfast-EMA | 5/5 | 1528 ± 328 | 1390 | 1190 | 1.00x | [1278, 1788] | -- | 90.96 ± 0.27 | -- | 9.8 ± 1.7 | 4.42 ± 0.18 |
| ⊥Grad | 0/5 | > 50000 | 50000 | -- | -- | [50000, 50000] | 0.007 | 71.65 ± 1.93 | 0.008 | -- | 7.19 ± 0.63 |
| CvAdamW (kappa) | 5/5 | 12000 ± 306 | 12000 | 11500 | 0.13x | [11750, 12200] | 0.012 | 91.61 ± 0.16 | 0.016 | 64.0 ± 9.4 | 4.87 ± 0.49 |
| CvAdamW (z-score) | 5/5 | 11900 ± 285 | 12000 | 11500 | 0.13x | [11700, 12100] | 0.012 | 91.73 ± 0.37 | 0.016 | 54.5 ± 5.6 | 4.26 ± 0.24 |
| Critical Windows (best: s1000_l10000) | 5/5 | 2082 ± 149 | 2040 | 1910 | 0.73x | [1976, 2196] | 0.016 | 89.97 ± 0.55 | 0.008 | 8.0 ± 0.6 | 3.05 ± 0.07 |
| Constrained norm (Omnigrok) | 5/5 | 30 ± 0 | 30 | 30 | 50.93x | [30, 30] | 0.007 | 91.13 ± 0.13 | 0.222 | 0.9 ± 0.2 | 3.75 ± 0.07 |
| CPR (Kappa-WS) | 0/5 | > 50000 | 50000 | -- | -- | [50000, 50000] | 0.007 | 74.51 ± 1.64 | 0.008 | -- | 3.93 ± 0.03 |
| CPR (standard-init bound) | 5/5 | 1342 ± 248 | 1250 | 1170 | 1.14x | [1206, 1564] | 0.222 | 90.20 ± 0.88 | 0.173 | 6.0 ± 1.0 | 4.07 ± 0.06 |
| Standard init (oracle) | 5/5 | 30 ± 0 | 30 | 30 | 50.93x | [30, 30] | 0.007 | 86.64 ± 1.12 | 0.008 | 0.7 ± 0.1 | 3.10 ± 0.07 |
| PNG-WD | 5/5 | 464 ± 104 | 410 | 370 | 3.29x | [386, 548] | 0.008 | 91.24 ± 0.10 | 0.151 | 7.0 ± 2.5 | 8.43 ± 4.08 |
| **Reported by Grokfast (Lee et al., 2024), one run** | | | | | | | | | | | |
| Baseline | 1 run | 44022 | -- | -- | 0.03x | -- | -- | 89.8 | -- | -- | -- |
| Grokfast-EMA | 1 run | 2001 | -- | -- | 0.76x | -- | -- | 91.2 | -- | -- | -- |

Threshold: val acc >= 84.40% = 0.95 x final val acc of mlp_baseline (88.84%, 5 seeds). Steps: mean ± std over the seeds that reach the threshold; median over all seeds (non-reaching seeds counted at their budget); best seed: fewest steps of one seed. CI: bootstrap 95 % interval of the censored steps. p: two-sided Mann-Whitney U against Grokfast-EMA. Final val acc: at the last evaluation. Times: optimisation only (no evaluation), same GPU. Grokfast rows: numbers published by Grokfast (one run, other GPU).
