| Method | Grokked | Steps to threshold | Median | Best seed | Speed-up | 95% CI of steps | p (steps) | Time to thr. (s) | ms/step |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0/10 | > 50000 | 50000 | -- | -- | [50000, 50000] | <0.001 | -- | 3.12 ± 0.06 |
| AdamW, WD | 10/10 | 5312 ± 1429 | 5250 | 3740 | 5.85x | [4537, 6209] | <0.001 | 18.2 ± 3.3 | 3.38 ± 0.54 |
| Grokfast-MA | 10/10 | 11573 ± 4863 | 13150 | 3330 | 2.69x | [8589, 14270] | <0.001 | 225.0 ± 118.1 | 19.31 ± 6.20 |
| Grokfast-EMA | 10/10 | 31100 ± 8844 | 32300 | 17800 | 1.00x | [25890, 36190] | -- | 116.9 ± 31.9 | 3.72 ± 0.13 |
| ⊥Grad | 10/10 | 631 ± 77 | 605 | 540 | 49.29x | [588, 677] | <0.001 | 5.9 ± 0.6 | 9.18 ± 0.92 |
| CvAdamW (kappa) | 10/10 | 11100 ± 3162 | 9850 | 7500 | 2.80x | [9380, 13060] | <0.001 | 53.2 ± 11.3 | 4.84 ± 1.16 |
| CvAdamW (z-score) | 10/10 | 30640 ± 8491 | 28100 | 21600 | 1.02x | [25980, 35950] | 0.734 | 126.4 ± 32.7 | 4.13 ± 0.19 |
| Critical Windows (best: s500_l10000) | 10/10 | 6248 ± 2088 | 6100 | 4040 | 4.98x | [5046, 7487] | <0.001 | 19.4 ± 6.8 | 3.05 ± 0.36 |
| Constrained norm (Omnigrok) | 0/10 | > 50000 | 50000 | -- | -- | [50000, 50000] | <0.001 | -- | 3.88 ± 0.11 |
| CPR (Kappa-WS) | 6/10 | 41450 ± 4888 | 46300 | 36500 | 0.75x | [41400, 47990] | 0.002 | 167.4 ± 19.3 | 4.02 ± 0.08 |
| CPR (standard-init bound) | 0/10 | > 50000 | 50000 | -- | -- | [50000, 50000] | <0.001 | -- | 4.49 ± 0.25 |
| PNG-WD | 10/10 | 6495 ± 3402 | 5700 | 3900 | 4.79x | [4916, 8706] | <0.001 | 62.3 ± 28.3 | 9.54 ± 1.90 |

Threshold: val acc >= 90%. Steps: mean ± std over the seeds that reach the threshold; median over all seeds (non-reaching seeds counted at their budget); best seed: fewest steps of one seed. CI: bootstrap 95 % interval of the censored steps. p: two-sided Mann-Whitney U against Grokfast-EMA. Times: optimisation only (no evaluation), same GPU.
