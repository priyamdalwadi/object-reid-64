# Does the vertical distribution of color distinguish lookalikes?

Two reviewers approved this ALOI development study. [Spatial histograms](https://thoth.inrialpes.fr/pubs/2006/LSP06/cvpr06_lana.pdf) and [our band study](stripes.md) motivate retaining where colors occur. Compare [original twin palettes](twins.md) against three joint pooled 128-bit histograms, each with the same 32 setup chroma bins duplicated across two regions. Use Gaussian 2026 and [Eigen 16](pyramid.md), 64 bytes each. No reserve access.

Use native eroded foreground and original mask bounds. For each retained pixel let y be row center relative to top divided by bounding height. Lower weights are 0.5 (uniform control), y (linear), or 1 for y >= 0.5 and zero otherwise (hard). Upper weight is the complement. One row maps to y=0.5. Normalize by valid pixel count, preserving region mass including zeros. Missing views stay missing. Average normalized opposing views, then [encode 64 roots jointly](pooled.md). Verify marginal recovery, byte round trips, reversal and sparsity. The uniform comparison controls for pooling and quantization. Height may separate similar colors but shift with pose.

Recompute both support adjustments and ID30 heads with the original first-gallery 24 pair and half-gap procedure. Check control parity, both directions, paired changes, both errors, rank and raw coverage. Separately compute retrospective maximum correct accepts under shared raw and half-gap confidence cutoffs satisfying both strict error budgets for first and rolling trials. Reject tied winners. These limits use labels and cannot set thresholds. All shifts repeat objects.

## Development results

Run [chroma_height.py](chroma_height.py) from CameraLab after pyramid. [Counts and paired changes](chroma-height.csv), [coverage](chroma-height-coverage.csv). Both controls reproduced. All marginal, reversal and byte checks passed. Among 417 complete enrollments no endpoint region was empty. Uniform, linear and hard lost 2747/13590, 2893/13590 and 1971/11779 occupied bins to quantization.

| Neural | Palette | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---|---:|---:|---:|---:|---:|
| Gaussian | Original |112|8|15445|907|9592|
| Gaussian | Uniform |112|8|15473|941|9350|
| Gaussian | Linear |111|9|15468|964|9526|
| Gaussian | Hard |109|7|14990|787|9570|
| Eigen | Original |109|6|15266|672|12672|
| Eigen | Uniform |109|6|15402|742|11946|
| Eigen | Linear |109|5|15404|693|12408|
| Eigen | Hard |107|3|14889|497|11792|

Linear versus uniform changed correct accepts by -5 and +2 and unfamiliar accepts by +23 and -49 respectively. Hard halves lost 483 and 513 hits. Gaussian uniform had 15 wrong known accepts, all others had zero. No first or rolling result met all targets. No change of default.

## Retrospective diagnostic only

[Shared cutoff search](chroma-height-hindsight.csv) used evaluation labels separately for each scope. For Eigen uniform the rolling maximum was 15960 hits (86.36%), 991 unfamiliar accepts and 1694 false pairs. The first-gallery maximum was 116 hits with 7 unfamiliar and 23 false pairs at separately selected cutoffs. These are neither a common operating point nor evidence of generalization. No fitted cutoffs are exported. The rolling maximum allowed far fewer false pairs than the calibrated 11946 yet more unfamiliar accepts. This motivates testing a tighter raw floor with confidence calibrated conditionally on passing it, using only the calibration split. Do not tune from evaluation scores. The independent reserve remains unopened.
