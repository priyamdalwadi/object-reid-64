# Query magnitude and identity

[Query-adaptive hashing](https://ieeexplore.ieee.org/abstract/document/6365824) motivates reusing existing stored signs with different query weights. For both [lead_quality](lead_quality.md) gap controls, compare cosine using normalized signed powers 0, .5, 2, 3 of each post-correction neural query branch. Sign zero is zero for all powers. Verify nonzero norms and power 1 parity. Include each winner similarity and its lead over the same primary runner. Train 16 additive features (primary rank) and an alternative with their gap interactions too. Check training-only scaling, scores on switched winners and paired decisions.

Both reviewers approved, flagging outliers at high powers. Same original training winners, reranked inference, calibration gates refitted at 17/34560 and 8236/1647360, 64 bytes per enrollment. Same 387 development products, first and rolling 22-item galleries, +/-90, >=85% correct accepted and <1% both errors. No independent validation.

## Results

[Counts](power-match.csv), [threshold audit](power-match-audit.csv), [paired changes](power-match-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|margin_gap_2000|1218 / 13|58529|1183|3872|84|58367|
|margin_add_2000|1205 / 15|57975|1055|4180|73|58132|
|margin_interact_2000|1206 / 15|57962|1065|4180|64|58087|
|rank_gap_2000|1215 / 13|58175|1045|4642|62|58362|
|rank_add_2000|1204 / 13|57671|997|4642|45|58005|
|rank_interact_2000|1204 / 13|57697|1003|4642|45|58025|

Run power_match.py from CameraLab after lead_quality. [Fits](power-match-fit.csv). Both controls reproduced. Rank additive prevented 91 unfamiliar accepts but added 43. It lost 562 hits and gained 58, falling short by 225 hits and 81 excess unfamiliar accepts. Absolute confidence shifts in paired rows include a change in constant origin, absorbed by recalibration. Hindsight totals also fell. No rolling pass. Keep the original rank_gap control.
