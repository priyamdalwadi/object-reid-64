# Joint foreground color in twelve bytes

Two reviewers approved seven development arms. The [cue audit](failure.md) found strong color contributions. Marginal quantiles discard which colors occur together in a pixel. Following [color indexing](https://www.cs.utexas.edu/~dana/Swain1.pdf) and [kernel codebooks](https://jvgemert.github.io/pub/eccv08KernelCodebook.pdf), replace the 96 patch signs with a 24-bin joint Lab histogram. Keep the separate appearance quantiles. No reserve access.

Use the native eroded foreground mask. Draw 256 pixels per setup view, replace only if needed, seed 2026. Fit 24 centers on these 12 identities only with Lloyd k-means, ten k-means++ starts, seed 2026. Weight OpenCV byte L by 0 or 0.5 in both fitting and encoding. No special gray handling. For all valid foreground pixels use nearest center (first on ties) or normalized Gaussian assignment with sigma 6 or 12. Compute unit-mass frequencies per view. Unavailable inputs remain invalid with zero frequency. Average opposing frequencies, square root, multiply by 15, round to nearest even and pack two digits per byte. Normalize decoded digits and compare against continuous square root query by cosine. Missing vectors score zero.

Refit all heads and gates with the same [two-way](two_way.md) ID30 pipeline, seed 2026, allowance 24, half gap, including both support paths. Report control reproduction, serialization checks, coverage, nonzero and saturated bins, shared costs and first and rolling results on all three ALOI development panels. Risk of losing texture and gray distinctions or smoothing out weak colors. The replacement changes both features and coding.

## Results

[Runner](palette.py), [scores](palette.csv) and [occupancy](palette-fit.csv). Run from CameraLab with the same physical development files. All original panel counts reproduced. The foreground availability mask matched native extraction. All arms kept 198 unavailable known exposures in the denominator. The 12-byte field round-tripped in the 64-byte record for valid enrollments. The 24 centers use 576 shared bytes per fitted model. The Windows joblib helper fell back to logical core detection. No edge timing claims.

| L weight | Sigma | First hits /132 | First unknown /708 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 | First rank /18480 | Nonzero bins /10008 | Saturated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Patch control | |105|7|14375|802|10384|18064| | |
|0|0|110|9|15235|1066|11264|18129|4529|2|
|0|6|110|9|14971|1067|10846|18100|5929|1|
|0|12|109|8|14828|998|10054|18025|7866|0|
|0.5|0|111|11|14771|1084|9262|18093|5267|1|
|0.5|6|109|11|14691|1121|9196|18094|5720|1|
|0.5|12|107|8|14488|910|10120|18062|7521|0|

Nearest chromatic assignment gained 229, 251 and 380 rolling hits respectively. It reached 82.44% with 0.44% pair errors but 1.08% unfamiliar accepts, 75 above the allowed count, and zero wrong known accepts. The first galleries still missed three hits and exceeded the unfamiliar budget by two. Even perfectly ranking all 132 first queries did not resolve rejection.

Half brightness with sigma 12 passed both pooled rolling error limits but failed the unfamiliar limit in two panels and the first galleries. No arm achieved the full target. Pursue joint chromatic information in development while retaining the original baseline. Overlapping shifts are not independent validation.
