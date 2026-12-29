# Do the last sign decisions discard quarter-turn information?

[Iterative quantization](https://pubmed.ncbi.nlm.nih.gov/24136430/) alternates binary codes and an orthogonal map. Test this step after [centroid subtraction](gate_sweep.md), without further centering. Both reviewers approved. They expect shared targets could preserve cross-view agreement but lose individual detail or overfit cardinal views.

Keep every bank weight, .5 residual update and channel width fixed. Normalize both neural residuals. For each branch compare unchanged sign, seeded 2026 Gaussian QR (positive R diagonal), and two 30-update ITQ adaptations from that same QR. Fit using only 240 original training objects at starts 0 and 90. Use either unit enrollment residual or its sum with the average of its two unit perpendicular query residuals (primary). Check near cancellation. Apply the same final rotation to enrollment and query, sign only the enrolled direction, zero positive. No query angles at inference. Serialize 192 and 128 bits plus unchanged 24 appearance bytes. Separately compare continuous float32 enrollment (1304 bytes) as a diagnostic, with identical pre-subtraction signs for bank attention.

Verify parity, orthogonality and cosine preservation. Report bit balance and distortion on genuine and nonmate pairs. Repeat both smooth fits and original calibration, rolling and first counts, strict retrospective gates separately. Targets >=85% correct accepted at measured +/-90 and <1% each unfamiliar accepts and pair errors, 64 bytes. Reused development products only.

## Results

All 64 full control rows and original records reproduced. Rotation checks passed. Smallest shared target norm exceeded 1.85. [Counts](sign-turn.csv), [cutoffs](sign-turn-audit.csv), [errors](sign-turn-error.csv).

|Encoding|First hits /1408|First unknown /1688|Rolling hits /68112|Unknown folds /46632 and /45040|Pairs /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Full|1084|11|51139|367 + 426|4290|31|52404|
|QR|1110|13|51151|589 + 295|5852|31|51947|
|ITQ|960|9|44448|332 + 136|4510|0|51363|
|Shared|948|9|43761|340 + 85|3256|0|51905|
|Float 1304 B|1090|13|51201|515 + 410|4994|14|51708|

Shared reduced mean unit-vector squared error from .409/.410 to .398/.401 (DINO/SigLIP), genuine cosine RMSE from .181/.183 to .178/.182 and nonmate RMSE from .086/.079 to .085/.078. Panel mean absolute sign bias remained high (.403/.333 to .406/.332). It lost 7378 correct hits, 3656 on pillows. The over-budget float comparison gained only 62 hits and added 132 unfamiliar errors. These results concern the final sign conversion only. They do not isolate earlier dimensionality reduction. Repeated shifts are dependent, and hindsight uses evaluation labels. Retain the original signs.
