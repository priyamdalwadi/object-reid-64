# Learning when to trust the leading score

[Quality-dependent fusion](https://www.sciencedirect.com/science/article/pii/S0031320309003495) motivates conditioning the verifier on the lead or top score. Reproduce [cue_rivals](cue_rivals.md) four-start margin and rank controls. Add standardized 34 base and 56 rival fields times tanh of the training-standardized primary gap (primary rank), top score, or both. Keep existing spread terms. Original winners, deleted offsets and training-only scaling for fitting. Apply to reranked winners. Use the original joint calibration with 17 unfamiliar accepts per 34560 and 8236 pair passes per 1647360.

Both reviewers favor gap alone and flag overfitting. Verify zero interaction parity, check score drift and local sensitivity to increasing the gap with other fields fixed. Report switched-winner changes. Same 387 development products, measured +/-90, first and rolling 22-entry galleries, 64 bytes, >=85% correct accepted and both error rates <1%. No independent claims.

## Results

[Counts](lead-quality.csv), [threshold audit](lead-quality-audit.csv), [paired changes](lead-quality-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|margin_2000|1213 / 13|58320|1210|3872|84|58283|
|margin_gap_2000|1218 / 13|58529|1183|3872|84|58367|
|margin_top_2000|1223 / 20|58490|1425|7876|94|57912|
|margin_both_2000|1228 / 23|58892|1528|10626|84|58137|
|rank_2000|1193 / 13|57214|947|4180|70|58375|
|rank_gap_2000|1215 / 13|58175|1045|4642|62|58362|
|rank_top_2000|1217 / 18|58382|1386|9922|82|58027|
|rank_both_2000|1218 / 22|58254|1280|4928|72|58002|

Run lead_quality.py from CameraLab after cue_rivals. [Fit checks](lead-quality-fit.csv). Both controls reproduced. Primary rank_gap gains 961 hits at the expense of 98 more unfamiliar accepts versus rank, with 129 more than the rolling limit of 916. Margin_gap adds 209 hits and avoids 27 unfamiliar accepts versus margin. Both gap-only methods pass pooled first but fail rolling. No new validation.

The primary confidence fell in 2712/159784 searches when the gap increased by 1e-5 with all other fields fixed, including a +0.5 times gap increment to secondary confidence. Neither control did so. This is a local sensitivity diagnostic, not a count of incorrect decisions. Mean reranked top and gap are +0.212 and +0.041 training standard deviations relative to original fitting centers. Paired file reports sums by switch status. A monotonic response to gap warrants testing.
