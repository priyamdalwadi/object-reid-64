# Can one side view verify stored front-back differences?

[PVEN](https://openaccess.thecvf.com/content_CVPR_2020/papers/Meng_Parsing-Based_View-Aware_Embedding_Network_for_Vehicle_Re-Identification_CVPR_2020_paper.pdf) uses labeled surface regions. Here approximate two visible faces by horizontal halves of the existing upright crop. Unlike [seam](seam.md), use four bands and keep the entire centroid baseline with unchanged 64-byte enrollment. Two reviewers approved and warned of asymmetric or thin silhouettes.

In each band split into equal width halves, omit any odd center column, require eight foreground pixels on each side. Use the original Lab and edge scales and compute signed half-differences. Compare with decoded enrollment steps, choosing one sign across all bands and channels by summed log1p absolute error, averaging tied error vectors. Alternatively ignore signs elementwise. Exclude unsupported bands including missing halves from selection and averaging, use zero extra features when no band overlaps. Verify half exchange and unchanged enrollment reversal. Append four channel means to both heads or signed to secondary only (primary experiment). Verify fixed primary rank and pair screen for secondary only. Report missing rates and thin (crop width less than half height) outcomes.

Repeat [gate_sweep](gate_sweep.md) centroid calibration, strict hindsight diagnostic, two folds, four starts, 387 reused products. Targets remain >=85% correct accepted at measured +/-90, below 1% raw and unfamiliar errors. No independent test.

## Results

All 6024 checksums and four-band appearance vectors matched. All 64 control rows reproduced. Secondary-only preserved primary scores, rank, raw cutoffs and raw counts. [Transfer](side-delta.csv), [calibration and hindsight](side-delta-audit.csv), [width breakdown](side-delta-paired.csv).

|Use|First hits /1408|First unfamiliar /1688|Rolling hits /68112|Unknown folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Full control|1084|11|51139|367 + 426|4290|31|52404|
|Secondary only|1132|21|52968|442 + 662|4290|107|52073|
|Signed both|1118|85|52132|2725 + 1918|8866|826|37623|
|Magnitude both|1116|70|51686|2356 + 1620|7568|683|37842|

Secondary gained 1829 correct including 1036 pillows, but unfamiliar accepts rose to 1.20%. Thin probes gained 272 hits, moving from 12 to 23 unfamiliar passes in 20136. Wider ones gained 1557 hits but moved from 781 to 1081 in 71536. Missing halves affected 311/2304 thin bands and 450/10080 others. Ten of 159784 within-panel comparisons had no usable band. Zero features can look like exact agreement. Treating the cue as ranking evidence greatly increased false matches. Even the secondary rule had lower hindsight capacity than the control under both fold budgets. Keep the control. Repeated probes are dependent. No independent test.
