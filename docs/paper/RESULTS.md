# Results of the paper (Wed Dec  2 12:28:28 +07 2026)

################ docs/paper/modmul_compare.md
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

################ docs/paper/mnist_compare.md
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

################ docs/paper/qm9_compare.md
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

################ docs/paper/parity_compare.md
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

################ docs/paper/parity_t90_compare.md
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

################ docs/paper/modmul_ablation.md
| Variant | Question | Grokked | Steps | Change | p (steps) | Verdict |
|---|---|---|---|---|---|---|
| PNG-WD | reference | 5/5 | 538 ± 39 | -- | -- | -- |
| **A. Components** | | | | | | |
| Norm gate only (one phase, constant WD) | What do the phases add? | 4/5 | 35306 ± 1936 | +7009% | 0.012 | important |
| + gradient EMA in Comprehension | Does a gradient filter still help? | 5/5 | 512 ± 31 | -5% | 0.344 | no effect |
| **B. Phases** | | | | | | |
| Warm-up: WD 0.01 from step 0 | Does delaying WD until memorisation help? | 0/5 | -- | +9194% | 0.007 | essential |
| Comprehension: WD not raised | Does raising WD after s1 help? | 4/5 | 35306 ± 1936 | +7009% | 0.012 | important |
| **C. Turning gates** | | | | | | |
| s1 not before step 500 | Does a too early s1 (fast memorisation) hurt? | 5/5 | 728 ± 31 | +35% | 0.012 | helps |
| Fixed s1 = 0.5 x online s1 | Is detecting s1 online better than a fixed step? | 4/5 | 542 ± 147 | +1839% | 0.753 | no effect |
| Fixed s1 = 1 x online s1 | Is detecting s1 online better than a fixed step? | 5/5 | 538 ± 39 | +0% | 1.000 | no effect |
| Fixed s1 = 2 x online s1 | Is detecting s1 online better than a fixed step? | 5/5 | 814 ± 46 | +51% | 0.012 | important |
| **D. Norm gate** | | | | | | |
| Gate on even with a standard init | Does the gate hurt when the init is standard? | 5/5 | 530 ± 32 | -1% | 0.831 | no effect |

Threshold: threshold stored in each run. Each variant changes one thing. Change and p use the censored steps of all seeds (Mann-Whitney). Verdict: essential = fewer than half of the seeds reach the threshold; important > 50 % slower; helps 10-50 % slower; variant faster > 10 % faster; each with p < 0.05. Otherwise: no effect.

################ docs/paper/mnist_ablation.md
| Variant | Question | Grokked | Steps | Change | p (steps) | Final val acc (%) | Δ (pp) | p (final acc) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| PNG-WD | reference | 5/5 | 464 ± 104 | -- | -- | 91.24 ± 0.10 | -- | -- | -- |
| **A. Components** | | | | | | | | | |
| Phases only (no norm gate) | What does the norm gate add? | 5/5 | 45950 ± 2328 | +9803% | 0.012 | 85.39 ± 0.63 | -5.85 | 0.008 | important; variant: lower final acc |
| + gradient EMA in Comprehension | Does a gradient filter still help? | 5/5 | 464 ± 104 | +0% | 1.000 | 91.52 ± 0.22 | +0.28 | 0.059 | no effect |
| **B. Phases** | | | | | | | | | |
| + phase 3: LR x0.1 after s2 | Does lowering the LR after grokking help? | 5/5 | 464 ± 104 | +0% | 1.000 | 89.05 ± 0.78 | -2.19 | 0.008 | variant: lower final acc |
| + phase 3: WD x0 after s2, same LR | Does changing the WD after grokking help? | 5/5 | 464 ± 104 | +0% | 1.000 | 91.42 ± 0.42 | +0.18 | 0.690 | no effect |
| + phase 3: WD x0.1 after s2, same LR | Does changing the WD after grokking help? | 5/5 | 464 ± 104 | +0% | 1.000 | 91.33 ± 0.26 | +0.09 | 1.000 | no effect |
| + phase 3: WD x0.5 after s2, same LR | Does changing the WD after grokking help? | 5/5 | 464 ± 104 | +0% | 1.000 | 91.36 ± 0.19 | +0.12 | 0.222 | no effect |
| + phase 3: WD x5 after s2, same LR | Does changing the WD after grokking help? | 5/5 | 464 ± 104 | +0% | 1.000 | 91.25 ± 0.09 | +0.01 | 1.000 | no effect |
| + phase 3: WD x10 after s2, same LR | Does changing the WD after grokking help? | 5/5 | 464 ± 104 | +0% | 1.000 | 91.23 ± 0.14 | -0.01 | 1.000 | no effect |
| **D. Norm gate** | | | | | | | | | |
| rho_ref from a fresh default init | Must the init scale be known? | 5/5 | 456 ± 100 | -2% | 0.916 | 91.32 ± 0.21 | +0.08 | 0.841 | no effect |
| rho_ref = norm at s1 | Should the gate only stop further growth? | 5/5 | 45950 ± 2328 | +9803% | 0.012 | 85.39 ± 0.63 | -5.85 | 0.008 | important; variant: lower final acc |
| Gate term added to the optimizer WD | Does the way the gate is applied matter? | 5/5 | 462 ± 102 | -0% | 1.000 | 91.32 ± 0.17 | +0.08 | 0.421 | no effect |
| Adam instead of AdamW (gate only) | Does the method need AdamW? | 5/5 | 464 ± 104 | +0% | 1.000 | 91.34 ± 0.24 | +0.10 | 0.151 | no effect |

Threshold: val acc >= 84.40% = 0.95 x final val acc of mlp_baseline (88.84%, 5 seeds). Each variant changes one thing. Change and p use the censored steps of all seeds (Mann-Whitney). Δ final acc in percentage points. Verdict: essential = fewer than half of the seeds reach the threshold; important > 50 % slower; helps 10-50 % slower; variant faster > 10 % faster; final acc differs by >= 0.2 pp; each with p < 0.05. Otherwise: no effect.

################ docs/paper/qm9_ablation.md
| Variant | Question | Grokked | Steps | Change | p (steps) | Min val loss | Δ | p (min loss) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| PNG-WD | reference | 10/10 | 5025 ± 8795 | -- | -- | 0.488 ± 0.203 | -- | -- | -- |
| **A. Components** | | | | | | | | | |
| Phases only (no norm gate) | What does the norm gate add? | 1/10 | 46000 | +887% | <0.001 | 2.2 ± 1.22 | +351% | <0.001 | essential |
| **B. Phases** | | | | | | | | | |
| + phase 3: LR x0.1 after s2 | Does lowering the LR after grokking help? | 10/10 | 4021 ± 6716 | -20% | 0.940 | 0.524 ± 0.132 | +7% | 0.385 | no effect |
| + phase 3: WD x0 after s2, same LR | Does changing the WD after grokking help? | 10/10 | 4550 ± 7653 | -9% | 1.000 | 0.45 ± 0.0785 | -8% | 0.734 | no effect |
| + phase 3: WD x0.1 after s2, same LR | Does changing the WD after grokking help? | 10/10 | 4904 ± 8570 | -2% | 0.970 | 0.48 ± 0.167 | -2% | 0.910 | no effect |
| + phase 3: WD x0.5 after s2, same LR | Does changing the WD after grokking help? | 10/10 | 5271 ± 9520 | +5% | 1.000 | 0.49 ± 0.187 | +0% | 0.791 | no effect |
| + phase 3: WD x5 after s2, same LR | Does changing the WD after grokking help? | 10/10 | 4002 ± 6551 | -20% | 0.970 | 0.421 ± 0.102 | -14% | 0.678 | no effect |
| + phase 3: WD x10 after s2, same LR | Does changing the WD after grokking help? | 10/10 | 4346 ± 7249 | -14% | 0.940 | 0.478 ± 0.13 | -2% | 0.791 | no effect |

Threshold: val loss <= 1. Each variant changes one thing. Change and p use the censored steps of all seeds (Mann-Whitney). Δ min val loss relative to PNG-WD. Verdict: essential = fewer than half of the seeds reach the threshold; important > 50 % slower; helps 10-50 % slower; variant faster > 10 % faster; min loss differs by >= 5 %; each with p < 0.05. Otherwise: no effect.

################ docs/paper/parity_ablation.md
| Variant | Question | Grokked | Steps | Change | p (steps) | Verdict |
|---|---|---|---|---|---|---|
| PNG-WD | reference | 10/10 | 9337 ± 4096 | -- | -- | -- |
| **A. Components** | | | | | | |
| Norm gate only (one phase, constant WD) | What do the phases add? | 0/10 | -- | +436% | <0.001 | essential |
| + gradient EMA in Comprehension | Does a gradient filter still help? | 4/10 | 36375 ± 7213 | +377% | <0.001 | essential |
| **B. Phases** | | | | | | |
| Warm-up: WD 0.1 from step 0 | Does delaying WD until memorisation help? | 10/10 | 8883 ± 4640 | -5% | 0.734 | no effect |
| Comprehension: WD not raised | Does raising WD after s1 help? | 0/10 | -- | +436% | <0.001 | essential |
| **C. Turning gates** | | | | | | |
| s1 not before step 500 | Does a too early s1 (fast memorisation) hurt? | 10/10 | 7618 ± 3211 | -18% | 0.325 | no effect |
| **D. Norm gate** | | | | | | |
| Gate on even with a standard init | Does the gate hurt when the init is standard? | 6/10 | 10568 ± 8113 | +182% | 0.160 | no effect |

Threshold: threshold stored in each run. Each variant changes one thing. Change and p use the censored steps of all seeds (Mann-Whitney). Verdict: essential = fewer than half of the seeds reach the threshold; important > 50 % slower; helps 10-50 % slower; variant faster > 10 % faster; each with p < 0.05. Otherwise: no effect.

################ docs/paper/modmul_sensitivity.md
| Hyperparameter | Value | Grokked | Steps | Change |
|---|---|---|---|---|
| **Memorisation threshold of s1** | | | | |
|  | 90 | 5/5 | 516 ± 32 | -4% |
|  | 95 | 5/5 | 528 ± 31 | -2% |
|  | 99 * | 5/5 | 538 ± 39 | -- |
|  | 99.9 | 5/5 | 560 ± 38 | +4% |
| **Comprehension weight decay (scale)** | | | | |
|  | x0.25 | 5/5 | 680 ± 54 | +26% |
|  | x1 * | 5/5 | 538 ± 39 | -- |
|  | x4 | 0/5 | -- | +9194% |

################ docs/paper/mnist_sensitivity.md
| Hyperparameter | Value | Grokked | Steps | Change | Final val acc (%) |
|---|---|---|---|---|---|
| **Gate strength lambda_norm, power p** | | | | | |
|  | 2, 1 | 5/5 | 1104 ± 268 | +138% | 91.36 ± 0.18 |
|  | 2, 2 | 5/5 | 718 ± 170 | +55% | 91.58 ± 0.21 |
|  | 2, 3 | 5/5 | 450 ± 107 | -3% | 91.44 ± 0.17 |
|  | 4, 1 | 5/5 | 972 ± 272 | +109% | 91.14 ± 0.21 |
|  | 4, 2 | 5/5 | 564 ± 151 | +22% | 91.52 ± 0.12 |
|  | 4, 3 | 5/5 | 1546 ± 975 | +233% | 90.23 ± 0.35 |
|  | 8, 1 | 5/5 | 944 ± 428 | +103% | 90.81 ± 0.22 |
|  | 8, 3 | 5/5 | 1178 ± 500 | +154% | 89.93 ± 0.21 |
|  | 8, 2 * | 5/5 | 464 ± 104 | -- | 91.24 ± 0.10 |
|  | 16, 1 | 5/5 | 724 ± 216 | +56% | 90.96 ± 0.17 |
|  | 16, 2 | 5/5 | 458 ± 151 | -1% | 91.09 ± 0.16 |
|  | 16, 3 | 5/5 | 1078 ± 377 | +132% | 89.93 ± 0.19 |
| **Gate threshold c** | | | | | |
|  | 0.8 | 5/5 | 452 ± 134 | -3% | 91.05 ± 0.18 |
|  | 1 * | 5/5 | 464 ± 104 | -- | 91.24 ± 0.10 |
|  | 1.2 | 5/5 | 504 ± 138 | +9% | 91.62 ± 0.16 |
|  | 1.5 | 5/5 | 606 ± 115 | +31% | 91.83 ± 0.45 |
| **Comprehension weight decay (scale)** | | | | | |
|  | x0.25 | 5/5 | 464 ± 104 | +0% | 91.38 ± 0.19 |
|  | x1 * | 5/5 | 464 ± 104 | -- | 91.24 ± 0.10 |
|  | x4 | 5/5 | 464 ± 104 | +0% | 91.27 ± 0.12 |

################ docs/paper/modmul_gradturn.md
| Method | Point | Step | CV | Gini | Top-10% |
|---|---|---|---|---|---|
| PNG-WD | start | 1 ± 0 | 2.823 ± 0.258 | 0.706 ± 0.013 | 0.571 ± 0.018 |
| PNG-WD | s1 | 290 ± 8 | 1.377 ± 0.049 | 0.569 ± 0.010 | 0.409 ± 0.011 |
| PNG-WD | threshold | 538 ± 39 | 3.001 ± 0.257 | 0.754 ± 0.020 | 0.637 ± 0.032 |
| Grokfast-EMA | start | 1 ± 0 | 2.823 ± 0.258 | 0.706 ± 0.013 | 0.571 ± 0.018 |
| Grokfast-EMA | threshold | 1104 ± 133 | 3.146 ± 0.699 | 0.789 ± 0.053 | 0.675 ± 0.069 |
| Baseline | start | 1 ± 0 | 2.823 ± 0.258 | 0.706 ± 0.013 | 0.571 ± 0.018 |
| Baseline | threshold | 35306 ± 1936 | 2.814 ± 0.243 | 0.820 ± 0.031 | 0.702 ± 0.048 |

################ docs/paper/mnist_gradturn.md
| Method | Point | Step | CV | Gini | Top-10% |
|---|---|---|---|---|---|
| PNG-WD | start | 1 ± 0 | 2.363 ± 0.039 | 0.789 ± 0.005 | 0.626 ± 0.009 |
| PNG-WD | s1 | 818 ± 179 | 2.681 ± 0.332 | 0.812 ± 0.017 | 0.665 ± 0.034 |
| PNG-WD | threshold | 464 ± 104 | 2.734 ± 0.315 | 0.809 ± 0.015 | 0.658 ± 0.029 |
| Grokfast-EMA | start | 1 ± 0 | 2.363 ± 0.039 | 0.789 ± 0.005 | 0.626 ± 0.009 |
| Grokfast-EMA | threshold | 1528 ± 328 | 3.762 ± 0.716 | 0.864 ± 0.034 | 0.779 ± 0.070 |
| Baseline | start | 1 ± 0 | 2.363 ± 0.039 | 0.789 ± 0.005 | 0.626 ± 0.009 |
| Baseline | threshold | 45950 ± 2328 | 6.081 ± 0.597 | 0.879 ± 0.006 | 0.788 ± 0.011 |

################ docs/paper/qm9_gradturn.md
| Method | Point | Step | CV | Gini | Top-10% |
|---|---|---|---|---|---|
| PNG-WD | start | 1 ± 0 | 5.687 ± 0.905 | 0.939 ± 0.012 | 0.931 ± 0.029 |
| PNG-WD | s1 | 473 ± 182 | 6.956 ± 2.060 | 0.937 ± 0.017 | 0.919 ± 0.036 |
| PNG-WD | threshold | 5025 ± 8795 | 8.100 ± 2.888 | 0.942 ± 0.021 | 0.926 ± 0.040 |
| Grokfast-EMA | start | 1 ± 0 | 5.687 ± 0.905 | 0.939 ± 0.012 | 0.931 ± 0.029 |
| Grokfast-EMA | threshold | 28821 ± 5951 | 15.887 ± 1.855 | 0.983 ± 0.006 | 0.995 ± 0.007 |
| Baseline | start | 1 ± 0 | 5.687 ± 0.905 | 0.939 ± 0.012 | 0.931 ± 0.029 |

################ docs/paper/parity_gradturn.md
| Method | Point | Step | CV | Gini | Top-10% |
|---|---|---|---|---|---|
| PNG-WD | start | 1 ± 0 | 2.027 ± 0.301 | 0.667 ± 0.028 | 0.494 ± 0.036 |
| PNG-WD | s1 | 94 ± 2 | 1.746 ± 0.166 | 0.665 ± 0.012 | 0.539 ± 0.024 |
| PNG-WD | threshold | 9337 ± 4096 | 3.264 ± 0.809 | 0.863 ± 0.045 | 0.785 ± 0.085 |
| Grokfast-EMA | start | 1 ± 0 | 2.027 ± 0.301 | 0.667 ± 0.028 | 0.494 ± 0.036 |
| Grokfast-EMA | threshold | 34086 ± 8780 | 7.776 ± 0.677 | 0.867 ± 0.025 | 0.742 ± 0.067 |
| Baseline | start | 1 ± 0 | 2.027 ± 0.301 | 0.667 ± 0.028 | 0.494 ± 0.036 |

################ docs/paper/extra.md
## ModMul: shape of the Comprehension rise and s1 smoothing

| variant | grokked | steps | p |
|---|---|---|---|
| png_wd | 5/5 | 538 ± 39 | -- |
| shape_linear | 5/5 | 584 ± 49 | 0.172 |
| shape_cosine | 5/5 | 602 ± 36 | 0.059 |
| shape_jump | 5/5 | 508 ± 31 | 0.206 |
| beta_0.5 | 5/5 | 528 ± 31 | 0.673 |
| beta_0.99 | 5/5 | 882 ± 30 | 0.012 |

## Automatic Comprehension decay

| task | start | grokked | steps | held decay | p |
|---|---|---|---|---|---|
| modmul | auto_x0.25 | 5/5 | 784 ± 50 | 0.00747 [0.00622, 0.00896] | 0.012 |
| modmul | auto_x1 | 5/5 | 608 ± 43 | 0.0207 [0.0207, 0.0207] | 0.059 |
| modmul | auto_x4 | 5/5 | 528 ± 38 | 0.04 [0.04, 0.04] | 0.599 |
| parity | auto_x0.25 | 10/10 | 7,904 ± 2,469 | 1.15 [0.799, 1.66] | 0.449 |
| parity | auto_x1 | 10/10 | 7,910 ± 3,133 | 1.85 [1.28, 2.22] | 0.363 |
| parity | auto_x4 | 10/10 | 4,656 ± 1,272 | 3.27 [2.06, 3.57] | 0.006 |

## MNIST: initialisation scale (3 seeds)

| init | method | median steps | final val acc |
|---|---|---|---|
| x1 | baseline | 30 | 86.55 ± 1.56 |
| x1 | wd_only | 30 | 91.23 ± 0.20 |
| x1 | grokfast_ema | 30 | 91.30 ± 0.27 |
| x1 | normproj | 30 | 91.19 ± 0.11 |
| x1 | png_wd | 30 | 86.55 ± 1.56 |
| x1 | abl_no_norm | 30 | 86.55 ± 1.56 |
| x2 | baseline | 30 | 90.60 ± 0.50 |
| x2 | wd_only | 30 | 91.44 ± 0.10 |
| x2 | grokfast_ema | 30 | 91.34 ± 0.46 |
| x2 | normproj | 30 | 91.19 ± 0.11 |
| x2 | png_wd | 30 | 91.77 ± 0.09 |
| x2 | abl_no_norm | 30 | 90.60 ± 0.50 |
| x4 | baseline | 12,750 | 89.50 ± 0.49 |
| x4 | wd_only | 250 | 90.92 ± 0.06 |
| x4 | grokfast_ema | 240 | 90.86 ± 0.17 |
| x4 | normproj | 30 | 91.19 ± 0.11 |
| x4 | png_wd | 120 | 92.03 ± 0.16 |
| x4 | abl_no_norm | 12,750 | 89.50 ± 0.49 |
| x8 | baseline | 44,250 | 85.35 ± 0.89 |
| x8 | wd_only | 1,480 | 91.01 ± 0.27 |
| x8 | grokfast_ema | 1,390 | 91.09 ± 0.28 |
| x8 | normproj | 30 | 91.19 ± 0.11 |
| x8 | png_wd | 390 | 91.20 ± 0.12 |
| x8 | abl_no_norm | 44,250 | 85.35 ± 0.89 |

## Stability after grokking (3 seeds)

| task | method | drops < 90 % | lowest | below 95 % | final |
|---|---|---|---|---|---|
| modmul | post_grokfast_ema | 9.0 | 13.4 | 5.8% | 99.74 ± 0.45 |
| modmul | post_grokfast_ema_long | 10.7 | 13.4 | 2.4% | 100.00 ± 0.00 |
| modmul | post_png_p3_lr | 0.7 | 84.0 | 0.4% | 99.99 ± 0.02 |
| modmul | post_png_p3_lr_long | 7.0 | 54.7 | 1.2% | 100.00 ± 0.00 |
| modmul | post_png_p3_lr_wd01_long | 14.3 | 18.6 | 2.2% | 90.61 ± 16.26 |
| modmul | post_png_p3_wd0 | 3.7 | 1.1 | 4.4% | 100.00 ± 0.00 |
| modmul | post_png_p3_wdx4 | 2.7 | 0.0 | 99.0% | 1.01 ± 0.00 |
| modmul | post_png_wd | 16.7 | 0.7 | 68.6% | 0.77 ± 0.00 |
| modmul | post_wd_only | 8.3 | 2.3 | 4.6% | 99.94 ± 0.10 |
| parity | post_orthograd | 0.0 | 95.5 | 0.0% | 100.00 ± 0.00 |
| parity | post_png_p3_lr | 0.3 | 83.6 | 44.8% | 94.60 ± 4.10 |
| parity | post_png_p3_wd0 | 0.0 | 91.1 | 29.4% | 96.20 ± 0.96 |
| parity | post_png_p3_wdx2 | 2.0 | 57.0 | 62.7% | 93.83 ± 4.34 |
| parity | post_png_wd | 0.0 | 90.1 | 32.0% | 99.53 ± 0.81 |
| parity | post_wd_only | 0.7 | 85.8 | 27.6% | 97.57 ± 4.21 |

################ Gini table and rank correlations (fig_gradients.py)
task          method          n      t*   s_min    lead     G0   Gmin  G(t*) rise>0
ModMul        baseline        4   35512    2165   33348  0.709  0.538  0.824   4/4
ModMul        wd_only         5    1000     160     840  0.699  0.586  0.627   5/5
ModMul        grokfast_ema    5    1100     210     890  0.699  0.697  0.814   5/5
ModMul        png_wd          5     540     240     300  0.699  0.560  0.746   5/5
ModMul: Spearman(s_gini_min, t_threshold) over 19 runs = 0.44 (p = 6.2e-02)
MNIST         baseline        5   46250      60   46190  0.790  0.751  0.879   5/5
MNIST         wd_only         5    1480     130    1350  0.790  0.746  0.858   5/5
MNIST         grokfast_ema    5    1390     130    1260  0.790  0.750  0.855   5/5
MNIST         png_wd          5     410     160     250  0.790  0.784  0.807   5/5
MNIST: Spearman(s_gini_min, t_threshold) over 20 runs = -0.38 (p = 1.0e-01)
QM9           wd_only         2   36750     865   35885  0.939  0.920  0.980   2/2
QM9           grokfast_ema    7   26750       1   26749  0.934  0.934  0.986   7/7
QM9           png_wd         10     740     205     535  0.939  0.906  0.941  10/10
QM9: Spearman(s_gini_min, t_threshold) over 19 runs = -0.15 (p = 5.3e-01)
Sparse parity wd_only        10    8450     195    8255  0.657  0.613  0.867  10/10
Sparse parity grokfast_ema    7   34700       1   34699  0.652  0.652  0.867   7/7
Sparse parity png_wd         10    9050     325    8725  0.657  0.610  0.857  10/10
Sparse parity: Spearman(s_gini_min, t_threshold) over 27 runs = -0.55 (p = 2.7e-03)


################ Figures
figs/fig_curves.pdf
figs/fig_gradients.pdf
figs/fig_initscale.pdf
figs/fig_method.pdf
figs/fig_teaser.pdf
figs/mnist_png_wd_dynamics.pdf
figs/modmul_png_wd_dynamics.pdf
figs/parity_png_wd_dynamics.pdf
figs/qm9_png_wd_dynamics.pdf
