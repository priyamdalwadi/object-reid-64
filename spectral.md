# How much of the learned metric fits in the sign code?

Two reviewers approved this development test. Follow the [domain metric blend](domain_metric.md) with identical half splits, training roles, threshold procedure and first and rolling comparisons. [ITQ](https://pubmed.ncbi.nlm.nih.gov/24136430/) motivates rotation before quantization. Here use a fixed orthogonal rotation and supervised metric directions. Unlike [earlier precision tests](precision.md), the projections follow the category-adapted metric at four starts.

Compare existing seed-2026 Gaussian sign coding after the learned symmetric root with retaining the leading d eigenvectors scaled by square roots of eigenvalues in descending order and multiplying by a seed-2026 Gaussian QR orthogonal matrix. d is 256 for DINO and 128 for SigLIP. Orient largest absolute coordinate positive (first on ties), QR diagonal positive. Deploy float32 maps in both roles with the original unit-normalized continuous query and two-view pooling. Both store 64 bytes including identical 16 Lab bytes. Separately serialize normalized float32 records after each projection and after the full learned symmetric root as over-budget diagnostics. Refit all scorers and gates.

Check control parity, nonzero norms, truncated cosine preservation under rotation, retained mass, effective rank, genuine and nonmate cosine RMSE against full learned cosine on unshifted all-pair matrices, and retrospective budgets. For signs report errors directly and after fixed asymptotic Gaussian correction sqrt(pi/2). Calibration drift can outweigh improved cosine accuracy. No independent validation. Require >=85% correct accepted at measured +/-90 degrees with both error rates <1% at 64 bytes.

## Findings

[Code](spectral.py), [calibrated counts](spectral.csv), [spectrum](spectral-spectrum.csv), [cosine errors](spectral-errors.csv), [retrospective budgets](spectral-budget.csv). Control counts and cutoffs reproduced. Rotation parity, norm and byte checks passed. No wrong known accepts. Only the first two rows meet the storage limit.

|Encoding|Bytes|First hits /1408|First unfamiliar /1688|Rolling hits /68112|Rank first|Eligible|Unfamiliar /91672|False pairs /3447136|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Gaussian signs|64|855|9|39347|66185|57488|463|15708|45816|
|Rotated signs|64|842|9|39128|66042|57783|503|16126|45046|
|Gaussian float|1552|870|10|39993|66465|56916|486|14542|45224|
|Rotated float|1552|884|10|40309|66444|57062|466|13640|45403|
|Full metric float|6160|883|9|40483|66490|56865|480|13596|45232|

Leading directions retained 91.4-91.5% of DINO mass and 68.4-68.7% of SigLIP mass. After the diagnostic scale correction, DINO mate/nonmate RMSE fell from 0.0233/0.0623 to 0.0224/0.0430 under rotated signs. SigLIP fell from 0.0328/0.1020 to 0.0313/0.0657. The correction was never used for decisions. Better approximation still lost 219 correct accepts and added 40 unfamiliar accepts.

Removing neural compression added 509 and 627 correct accepts across the two folds, 1.67 percentage points overall. It left the 16-byte appearance summary and two-view pooling intact. Each model received its own calibrated thresholds. Full floats did worse at retrospective matched budgets, so this experiment gives little support for prioritizing finer neural quantization. These results are specific to this pipeline and these repeated development galleries. No fresh validation.
