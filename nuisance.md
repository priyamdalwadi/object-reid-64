# Suppressing view changes learned at setup

[Nuisance attribute projection](https://www.ll.mit.edu/r-d/publications/nuisance-attribute-projection) and [cross-view discriminant analysis](https://openaccess.thecvf.com/content_cvpr_2015/papers/Liao_Person_Re-Identification_by_2015_CVPR_paper.pdf) motivate removing shared within-object variation. Here the previous [N2P0](uncertainty.md) features, compensation and hue.py cross-category training and gates stay fixed in design, with a separate refit per arm. Ten previous development panels, both original and all overlapping shifts, no new validation. Two agents reviewed before testing.

For each neural branch, use the 48 images of 12 setup objects only. Subtract separate front/back and side means. Subtract each setup object's mean of the four residuals. Compute float64 SVD, retain directions with singular value above 1e-6 times the largest, cap at 35 given 12 object means and one independent role contrast. Compare unmodified baseline, top 4, top 12 and all retained directions, each at half and full removal. Apply each float32 basis independently to centered images, subtracting strength times the orthogonal projection. Never estimate an evaluation ID mean. Restore role mean for the existing encoder. Normalize with 1e-12 norm floor, zero stays zero. Enrollment cosine and signs use the transformed enrollment views only. Verify baseline count parity. Report discarded energy, residual norms, saturation, shared basis storage, rank and both errors. The hypothesis is that a common change in viewpoint obscures identity. Removing too much may erase distinguishing shape. No selection by panel.

[Implementation](nuisance.py), [counts](nuisance-summary.csv), [shifts](nuisance-shifts.csv), [audit](nuisance-audit.csv). Run nuisance.py after signed_extract.py from CameraLab. All 22 control summaries matched. Each basis had numerical rank 35, with 24576, 73728 or 215040 shared float32 bytes per panel for two branches. Minimum output norm 0.177. At most 0.013% of comparisons in any branch and panel saturated.

| Directions | Strength | Original correct /440 | Original unfamiliar /827 | Correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Ranked first /46068 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 |0|350|9|34641|676|7174|45651|
| 4 |0.5|351|10|35055|754|8029|45688|
| 4 |1|330|8|33067|632|7755|45718|
| 12 |0.5|347|10|34659|704|7582|45713|
| 12 |1|333|9|33627|634|7398|45789|
| 35 |0.5|343|9|34080|658|7729|45708|
| 35 |1|333|9|33667|658|7411|45713|

The half-strength four-direction arm gained 414 correct trials but admitted 78 more unfamiliar queries. Its pillow count was only 1486/5324. The highest rank count came from fully removing twelve directions, which lost 1014 accepted hits. No arm qualifies. Keep the unmodified N2P0 as a matched control.

## Profile variability

Two reviewers approved this follow-up before fitting. Motivated by [cross-view metric learning](https://openaccess.thecvf.com/content_cvpr_2015/papers/Liao_Person_Re-Identification_by_2015_CVPR_paper.pdf) and [covariance shrinkage](https://scikit-learn.org/stable/modules/covariance.html). Return to N2P0. Add one distance channel learned on each panel's twelve setup IDs, with no change to the 64 bytes. Use the same 24 profile components in query minus decoded enrollment order, with opposing enrollment codes averaged then rounded. Assert valid masks. Weight both sides and every setup ID equally. Fit population mean and covariance on these 24 residuals only. Use raw or signed log1p of absolute residuals. Keep diagonal only or shrink 75% toward diagonal. Add one squared input unit to the diagonal for raw, log(2) squared for transformed. Add log1p of squared Mahalanobis distance divided by 24, using a Cholesky solve. Same score training, folds, nested gates, correlated shifts and control parity. Report shared parameter bytes and category risks. Twelve independent IDs may poorly estimate rare deviations.

[Code](profile_metric.py), [panel counts](profile-metric-summary.csv) and [all shifts](profile-metric-shifts.csv). Run profile_metric.py --extract from CameraLab after reference_quantiles.py and signed_extract.py. The 480 setup photos yielded complete profiles. The 22 control summaries matched. The additional mean and dense Cholesky factor are 4800 bytes per panel in float64. The diagonal version could use 384 bytes with vector storage. These exclude temporary arrays and the extra shared score coefficient. No per-object increase.

| Profile metric | Original correct /440 | Original unfamiliar /827 | Correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Worst unfamiliar | Worst false pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control |350|9|34641|676|7174|4.05%|0.81%|
| Raw diagonal |349|10|34410|790|7563|4.05%|0.52%|
| Raw shrinkage |347|10|34095|775|7573|4.31%|0.52%|
| Log diagonal |346|10|34535|755|7586|3.91%|0.62%|
| Log shrinkage |343|10|34141|718|7615|3.91%|0.57%|

All four added distances lost correct trials and increased both pooled error counts. Stools had the highest unfamiliar rate in all settings. Planters had the highest pair error for the control and stools for the four alternatives. Neither experiment establishes a deployment gain. All results reuse prior development objects.
