# Can DINO and SigLIP correct each other before quantization?

[Feature fusion for re-identification](https://www.sciencedirect.com/science/article/pii/S0950705121002045) motivates testing interactions. Unlike [cross mining](cross_mining.md), learn a single KISSME-style matrix using aligned difference vectors. Both reviewers expect partial coupling to be less sensitive to noisy correlations.

Same role assignments and weights as dual_gate. Center and normalize each branch separately, normalize its pooled two-view direction separately, concatenate differences against a single query. Estimate 1536-dimensional positive and nonmate moments, retain branch-specific ridge and scale only the two off-diagonal blocks by zero, .5 (primary) or one. Subtract the two regularized inverse matrices and retain the symmetric positive part. Multiply each half of its symmetric square root by the corresponding original seeded Gaussian matrix. Match branch scale using the mean diagonal of each positive block. Verify the zero solution against separate projections and use their original arithmetic for zero to avoid numerical sign drift. No evaluation statistics in fitting.

Use both updated projections for reference, query and enrollment. Bank inputs remain single images. For coupled enrollment project the separately normalized two-view means, without using side photos. Repeat .5 bank subtraction and 64-byte coding, original smooth training, joint gate calibration and hindsight diagnostics. Verify zero control, effective ranks, cross-block energy, bit changes and score correlations. Same 387 development products, four starts, 85% accepted at measured +/-90 and both error rates below 1%. No new validation.

## Results

The zero-coupling maps matched the independent projections numerically and the original path reproduced all 64 control rows. Appearance bytes stayed fixed. [Counts](coupled-metric.csv), [thresholds](coupled-metric-audit.csv), [spectra](coupled-metric-fit.csv), [record changes](coupled-metric-codes.csv).

|Coupling|First hits /1408|First unknown /1688|Rolling hits /68112|Unknown folds /46632 and /45040|Pairs /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Zero|1084|11|51139|367 + 426|4290|31|52404|
|Half|1070|12|50125|401 + 351|3938|14|52323|
|Full|1079|29|49607|746 + 401|4752|14|52123|

Half changed 4.15% of neural bits, reduced unfamiliar accepts by 41 and cost 1014 hits, including 648 pillows. Full changed 11.50% and put about 25.5% of root energy in cross blocks, versus 2.7% for half. Effective rank fell from 469-471 to 340-342. Panel mean nonmate score correlation rose from .595 to .671. Neither improved even the fold-specific hindsight result. Keep separate features. Reused probes are dependent. No independent test.
