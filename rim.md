# Local end bands within the 64-byte record

The [recurring pairs](recurring.md) include shape and surface differences near rims. Inspired by [LOMO](https://openaccess.thecvf.com/content_cvpr_2015/papers/Liao_Person_Re-Identification_by_2015_CVPR_paper.pdf) and [earlier bands](stripes.md), replace offsets 60 through 63 only. Two reviewers approved all eight arms. Freeze [setup24-log](kernels.md), development identities, 2026, two-way ID30 refits, pair allowance 24 and half-gap rule. No reserve access or changing cases.

Compare original, four zero bytes (60 active), and six replacements. Assign foreground pixels by original mask box relative row center to intervals split at 15%, 50%, 85% (equality enters later band). Use native 3 by 3 erosion and full eroded foreground mean for a band below eight pixels. Unusable views stay invalid. Four single-channel arms use mean OpenCV byte Lab lightness, twice chroma magnitude relative to 128, or 48 log1p of gradient magnitude or absolute vertical derivative divided by four inside log1p. Use 3 by 3 float Sobel on byte gray. Two more arms store first and last bands only, top first, using a and b, or lightness and gradient, per band.

Clip band means to [0,255]. Average opposing views then round to nearest even. Compare continuous query values against decoded bytes by the same scaled log of mean absolute difference as for silhouette, one term. Keep both support paths aligned. Report control reproduction, paired outcomes, fallback and clipping, and recurring-pair false accepts. Narrow bands may track markings but also tilt or segmentation errors. All results exploratory.

## Outcome

[Runner](rim.py), [paired counts](rim.csv), [coverage](rim-coverage.csv). Run from CameraLab after the kernel study. Control counts reproduced. The zero arm had unit scale, zero coefficient and zero comparison values. Among 1673 usable images only 31 of 6692 band positions used the fallback, all at the ends (31 of 3346 for the outer-only variants). No valid band means clipped or saturated. No accepted wrong known identities.

| Field | First correct /132 | First unfamiliar /708 | Rolling correct /18480 | Unfamiliar /99120 | Wrong pairs /2568720 | Of unfamiliar errors, recurring |
|---|---:|---:|---:|---:|---:|---:|
| Outline |109|7|15227|907|11858|687|
| Empty |110|7|15202|883|11594|677|
| Lightness |110|7|15136|909|10032|691|
| Chroma |109|7|15138|904|11836|691|
| Gradient |109|7|15111|883|11462|676|
| Vertical derivative |109|7|15049|866|11462|675|
| Outer a,b |108|6|15193|874|11132|666|
| Outer lightness and gradient |109|7|15138|958|10076|694|

All replacements lost rolling hits against both controls. Outer a,b eliminated a net 21 recurring errors versus outline but only 11 versus empty. Vertical derivative improved first rank by 30 over outline while losing 178 correct accepts. Even the lowest third-panel unfamiliar count (542 with outer lightness and gradient) exceeded 330. Keep the outline baseline. The four bytes have a small observed effect here and could instead retain uncertainty across enrollment views. This audit uses overlapping development galleries and previously selected recurring pairs.
