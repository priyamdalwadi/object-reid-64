# Extreme feature values in the match head

Both reviewers approved this 14-arm ALOI development study. [Burbidge et al.](https://www.tandfonline.com/doi/abs/10.1080/01621459.1988.10478575) motivate an inverse hyperbolic sine transform for extreme observations. Here we transform the input features of the matcher. Test both [PP16 controls](query_warp.md), native and maximum, against asinh(a z)/a and sign(z) log1p(a abs(z))/a for a = 0.5, 1 and 2. Apply once to every standardized feature z using the corresponding control fit scaler throughout, including setup and query corrections. Keep the intercept, invalid masks, ID30 weights, L2 penalty and 64 bytes unchanged. Refit heads and first calibration gates per arm as before.

This could soften unusually large discrepancies at quarter turns, but also weaken evidence against impostors and change effective regularization. Check gradients, convergence, parity, paired changes and both errors for every panel. No reserve.

## Results

[Runner](soft_tail.py), [outcomes by panel](soft-tail.csv), [fit checks](soft-tail-fit.csv). Control counts reproduced and all 42 fits converged. Maximum gradient below 4.8e-7 and check error below 7e-11.

Native asinh at a=1 gained 60 net hits. Pooled over repeated rotations it met all three numerical thresholds with 15754/18480 correct, 973/99120 unfamiliar and 9878/2568720 false pairs. But the first galleries accepted 9/708 unfamiliar objects, panel 0 accepted 561/33040 and panel 1 recognized only 4644/6160. The original 15 wrong known accepts persisted in total. Native log at 0.5 narrowly failed even pooled rejection (992 exceeds 991). These are correlated development counts.

Maximum asinh at a=2 gained 108 net hits including 51 on large width changes with zero wrong known accepts. It passed the first galleries (113 correct, 6 unfamiliar accepts, 88 false pairs) and stayed below 1% unfamiliar on all three rolling panels. Its 15602 rolling hits still missed by 106. No independent validation claimed.
