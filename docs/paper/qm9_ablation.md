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
