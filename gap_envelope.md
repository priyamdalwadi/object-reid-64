# Monotonic response to the winner's lead

[Monotonic envelopes](https://proceedings.neurips.cc/paper/2020/file/8ab70731b1553f17c11a3bbc87e0b605-Paper.pdf) motivate a grid adaptation to [lead_quality](lead_quality.md) rank_gap and margin_gap. Reproduce both originals. Hold every other input fixed and recompute the total confidence including half-gap, spread and interaction terms for gaps 0 to 256 at .25 intervals. Compare piecewise-linear grid control, reverse cumulative minimum (primary rank), forward cumulative maximum and midpoint. Clamp outside. This constraint only applies holding other evidence fixed.

Both reviewers approved and flag endpoint effects. Verify interpolation against the direct formula, ordering, monotonicity, clamping and endpoint use. Compare paired changes vs grid and grid vs original. Recalibrate each using original four-start joint limits, identical raw scores, 64-byte records, 387 development products, first and rolling 22-entry galleries at +/-90 degrees. Require >=85% correct accepts and both errors <1%. No independent test.

## Results

[Counts](gap-envelope.csv), [threshold audit](gap-envelope-audit.csv), [paired changes](gap-envelope-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|margin_gap_2000|1218 / 13|58529|1183|3872|84|58367|
|margin_gap_2000_grid|1218 / 13|58529|1183|3872|84|58367|
|margin_gap_2000_lower|1218 / 13|58515|1183|3872|84|58367|
|margin_gap_2000_upper|1218 / 13|58541|1183|3872|84|58381|
|margin_gap_2000_mid|1218 / 13|58537|1183|3872|84|58373|
|rank_gap_2000|1215 / 13|58175|1045|4642|62|58362|
|rank_gap_2000_grid|1215 / 13|58175|1045|4642|62|58362|
|rank_gap_2000_lower|1215 / 13|58175|1045|4642|62|58362|
|rank_gap_2000_upper|1215 / 13|58182|1045|4642|62|58362|
|rank_gap_2000_mid|1215 / 13|58177|1045|4642|62|58362|

Run gap_envelope.py from CameraLab after lead_quality. [Grid diagnostics](gap-envelope-grid.csv). Direct checks at gaps 0, 7.25 and 256 passed. Largest interpolation error below .002. No development clamping or far-endpoint reductions. Pooled counts reproduced by interpolation. Primary rank lower changed 7193 interpolated scores but net changes were zero hits and zero unfamiliar accepts. The upper rank envelope added seven hits. All envelopes leave the unfamiliar counts unchanged. Monotonicity alone does not resolve the failure.
