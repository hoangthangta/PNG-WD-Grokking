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
