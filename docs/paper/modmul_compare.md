| Method | Grokked | Steps to threshold | Median | Best seed | Speed-up | 95% CI of steps | p (steps) | Time to thr. (s) | ms/step |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 4/5 | 35306 ± 1936 | 35875 | 32775 | 0.03x | [34180, 44205] | 0.008 | 464.0 ± 24.6 | 13.19 ± 0.36 |
| AdamW, WD | 5/5 | 1020 ± 85 | 1000 | 930 | 1.08x | [956, 1084] | 0.310 | 14.1 ± 1.0 | 13.84 ± 0.43 |
| Grokfast-MA | 5/5 | 1905 ± 1348 | 1640 | 800 | 0.58x | [1112, 3107] | 0.310 | 123.3 ± 87.4 | 64.15 ± 3.65 |
| Grokfast-EMA | 5/5 | 1104 ± 133 | 1100 | 900 | 1.00x | [992, 1206] | -- | 14.5 ± 3.2 | 13.00 ± 1.57 |
| ⊥Grad | 4/5 | 1142 ± 541 | 1270 | 650 | 0.97x | [834, 30500] | 0.690 | 26.6 ± 10.9 | 24.06 ± 2.11 |
| CvAdamW (kappa) | 5/5 | 6330 ± 953 | 6000 | 5575 | 0.17x | [5710, 7160] | 0.008 | 75.9 ± 11.8 | 11.99 ± 0.14 |
| CvAdamW (z-score) | 5/5 | 9545 ± 809 | 9175 | 8700 | 0.12x | [8935, 10155] | 0.008 | 130.1 ± 10.9 | 13.63 ± 0.08 |
| Critical Windows (best: s100_l2000) | 5/5 | 1178 ± 112 | 1110 | 1090 | 0.94x | [1098, 1272] | 0.528 | 15.3 ± 1.5 | 13.00 ± 0.80 |
| Constrained norm (Omnigrok) | 5/5 | 14110 ± 2368 | 13400 | 11850 | 0.08x | [12540, 16060] | 0.008 | 210.2 ± 34.1 | 14.91 ± 0.10 |
| CPR (Kappa-WS) | 5/5 | 15875 ± 2247 | 17350 | 13200 | 0.07x | [14135, 17540] | 0.008 | 245.4 ± 35.6 | 15.45 ± 0.13 |
| CPR (standard-init bound) | 5/5 | 3652 ± 2621 | 2850 | 1430 | 0.30x | [1994, 5886] | 0.008 | 56.5 ± 39.8 | 15.67 ± 0.65 |
| PNG-WD | 5/5 | 538 ± 39 | 540 | 500 | 2.05x | [510, 570] | 0.012 | 10.7 ± 1.2 | 19.92 ± 2.21 |
| **Reported by Grokfast (Lee et al., 2024), one run** | | | | | | | | | |
| Baseline | 1 run | 39890 | -- | -- | 0.03x | -- | -- | -- | -- |
| Grokfast-MA | 1 run | 790 | -- | -- | 1.40x | -- | -- | -- | -- |
| Grokfast-EMA | 1 run | 910 | -- | -- | 1.21x | -- | -- | -- | -- |

Threshold: threshold stored in each run. Steps: mean ± std over the seeds that reach the threshold; median over all seeds (non-reaching seeds counted at their budget); best seed: fewest steps of one seed. CI: bootstrap 95 % interval of the censored steps. p: two-sided Mann-Whitney U against Grokfast-EMA. Times: optimisation only (no evaluation), same GPU. Grokfast rows: numbers published by Grokfast (one run, other GPU).
