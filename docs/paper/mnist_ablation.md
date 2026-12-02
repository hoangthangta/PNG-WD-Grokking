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
