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
