# Extreme feature values in the match head

Both reviewers approved this 14-arm ALOI development study. [Burbidge et al.](https://www.tandfonline.com/doi/abs/10.1080/01621459.1988.10478575) motivate an inverse hyperbolic sine transform for extreme observations. Here we transform the input features of the matcher. Test both [PP16 controls](query_warp.md), native and maximum, against asinh(a z)/a and sign(z) log1p(a abs(z))/a for a = 0.5, 1 and 2. Apply once to every standardized feature z using the corresponding control fit scaler throughout, including setup and query corrections. Keep the intercept, invalid masks, ID30 weights, L2 penalty and 64 bytes unchanged. Refit heads and first calibration gates per arm as before.

This could soften unusually large discrepancies at quarter turns, but also weaken evidence against impostors and change effective regularization. Check gradients, convergence, parity, paired changes and both errors for every panel. No reserve.
