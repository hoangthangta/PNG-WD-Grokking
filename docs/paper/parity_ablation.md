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
