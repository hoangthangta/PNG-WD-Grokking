| Method | Grokked | Steps to threshold | Median | Best seed | Speed-up | 95% CI of steps | p (steps) | Min val loss | p (min loss) | Final val loss | Time to thr. (s) | ms/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0/10 | > 50000 | 50000 | -- | -- | [50000, 50000] | 0.002 | 5.77 ± 4.34 | 0.002 | 8.37 ± 6.87 | -- | 5.62 ± 0.41 |
| AdamW, WD | 2/10 | 36750 ± 12728 | 50000 | 27750 | 0.78x | [42900, 50000] | 0.018 | 1.53 ± 0.78 | 0.045 | 2.49 ± 2.58 | 149.7 ± 42.3 | 4.49 ± 0.57 |
| Grokfast-MA | 3/10 | 34167 ± 12238 | 50000 | 20250 | 0.84x | [38875, 50000] | 0.063 | 2.1 ± 1.37 | 0.212 | 2.66 ± 1.7 | 1100.3 ± 680.2 | 40.50 ± 12.59 |
| Grokfast-EMA | 7/10 | 28821 ± 5951 | 32125 | 21500 | 1.00x | [28725, 41850] | -- | 1.5 ± 1.95 | -- | 2.85 ± 3.3 | 194.0 ± 41.5 | 6.73 ± 0.46 |
| ⊥Grad | 0/10 | > 50000 | 50000 | -- | -- | [50000, 50000] | 0.002 | 138 ± 291 | 0.001 | 4.05e+03 ± 5.85e+03 | -- | 11.14 ± 0.22 |
| CvAdamW (kappa) | 10/10 | 5280 ± 1083 | 5250 | 3800 | 5.46x | [4650, 5913] | <0.001 | 0.509 ± 0.0796 | <0.001 | 0.66 ± 0.153 | 27.9 ± 5.4 | 5.23 ± 0.04 |
| CvAdamW (z-score) | 10/10 | 13900 ± 10011 | 9875 | 7000 | 2.07x | [9125, 20300] | 0.002 | 0.543 ± 0.183 | 0.006 | 0.682 ± 0.13 | 73.4 ± 53.7 | 5.23 ± 0.09 |
| Critical Windows (best: paper) | 5/10 | 32850 ± 9509 | 49875 | 27000 | 0.88x | [34874, 47850] | 0.211 | 2.33 ± 2.39 | 0.427 | 3.53 ± 3.57 | 171.8 ± 51.4 | 5.10 ± 0.21 |
| Constrained norm (Omnigrok) | 10/10 | 322 ± 186 | 295 | 90 | 89.51x | [221, 441] | <0.001 | 0.494 ± 0.124 | <0.001 | 0.676 ± 0.114 | 3.3 ± 1.0 | 6.24 ± 0.11 |
| CPR (Kappa-WS) | 1/10 | 33500 | 50000 | 33500 | 0.86x | [45050, 50000] | 0.008 | 5.9 ± 6.11 | 0.017 | 14.5 ± 22.9 | 257.9 | 7.45 ± 0.10 |
| CPR (standard-init bound) | 10/10 | 2011 ± 902 | 1930 | 970 | 14.33x | [1527, 2597] | <0.001 | 0.51 ± 0.187 | 0.006 | 0.638 ± 0.186 | 16.4 ± 6.8 | 7.43 ± 0.06 |
| Standard init (oracle) | 10/10 | 321 ± 187 | 290 | 80 | 89.79x | [220, 441] | <0.001 | 0.477 ± 0.107 | <0.001 | 0.632 ± 0.155 | 3.8 ± 1.0 | 5.08 ± 0.06 |
| PNG-WD | 10/10 | 5025 ± 8795 | 740 | 290 | 5.74x | [720, 10611] | <0.001 | 0.488 ± 0.203 | 0.005 | 0.65 ± 0.191 | 37.3 ± 56.7 | 6.58 ± 0.10 |
| **Reported by Grokfast (Lee et al., 2024), one run** | | | | | | | | | | | | |
| Baseline | 1 run | -- | -- | -- | -- | -- | -- | 0.00659 | -- | -- | -- | -- |
| Grokfast-EMA | 1 run | -- | -- | -- | -- | -- | -- | 0.00348 | -- | -- | -- | -- |

Threshold: val loss <= 1. Steps: mean ± std over the seeds that reach the threshold; median over all seeds (non-reaching seeds counted at their budget); best seed: fewest steps of one seed. CI: bootstrap 95 % interval of the censored steps. p: two-sided Mann-Whitney U against Grokfast-EMA. Min val loss: lowest validation loss over the run (Grokfast protocol); final: at the last evaluation. Times: optimisation only (no evaluation), same GPU. Grokfast rows: numbers published by Grokfast (one run, other GPU). Grokfast QM9 losses use its own target scale and are not comparable to ours.
