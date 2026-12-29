# Additional texture evidence for asymmetric objects

Two reviewers approved this development experiment. [LOMO](https://openaccess.thecvf.com/content_cvpr_2015/papers/Liao_Person_Re-Identification_by_2015_CVPR_paper.pdf) motivates combining color and texture. Earlier [vertical contrasts](band_grad.md) replaced the horizontal edges. Here keep those edges, both face codes and the [dual gate](dual_gate.md) scaled winner score plus half original gap. Use identical folds, calibration and fixed-raw retrospective diagnostics.

Compare full, first 160 DINO signs with four zero bytes and two additions at offsets 20-23. Test the cached relative vertical contrast and mean vertical neighbor differences at offsets +/-1 and +/-2. Average valid opposing bytes per band and round nearest even. Keep zero for missing. Compare matched bands by log(1+absolute code difference) and take mean, median and 75% order statistics as in record64. Use those three extra inputs in the secondary scorer alone or both smooth scorers. Keep the original mixture selection. Verify 64-byte packing, support, cache alignment, full control and unchanged padded primary decisions for secondary-only models.

Report first and rolling outcomes, paired gains, losses, rank changes and unfamiliar errors versus each control. Stratify by thin query (width below half height from row_warp). Both reviewers expect possible gains on patterned products and sensitivity to resizing. Keep all cases, >=85% accepted correct at measured +/-90 degrees, <1% pair and unfamiliar errors. No fresh validation.

## Findings

[Implementation](supplement.py), [decisions](supplement.csv), [paired results](supplement-paired.csv), [retrospective counts](supplement-budget.csv). Original decisions reproduced. Secondary-only arms exactly preserved padded primary scores and pair thresholds. In the paired table, absent gains are new false accepts and losses are prevented false accepts. The two controls give separate comparisons of the same searches.

|Texture|First correct /1408|First unfamiliar /856 and /832|First pairs /66704|Rolling correct /68112|Rank first|Unfamiliar /91672|False pairs /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Full|1027|15, 4|415|48359|66857|878|17908|0|48719|
|Pad|1034|16, 4|413|48763|66828|954|17732|0|48479|
|Relative secondary|1089|16, 8|413|50918|66828|1102|17732|14|49534|
|Relative both|1088|19, 10|433|51006|66513|1260|18194|65|48773|
|Multiscale secondary|1023|13, 0|413|47217|66828|683|17732|0|49981|
|Multiscale both|993|11, 1|401|46139|66774|653|15664|0|50041|

Multiscale secondary prevented 235 of 878 original unfamiliar accepts and introduced 40. None of those changes switched leaders. It cost 1142 net correct decisions, including a loss of 1653 on pillows. Against padding alone it prevented 304 and added 33, losing 1546 net hits. On thin views it reduced unfamiliar accepts from 41 to 20 of 20182 and reduced correct accepts from 8983 to 8729 of 12760. Relative both improved thin correct accepts to 9815 but raised thin unfamiliar accepts to 180. Overall its 671/46632 and 589/45040 rolling unfamiliar accepts exceeded 1% in both folds.

Only the multiscale variants met both pooled error limits in first and rolling galleries. Both still exceeded the first-gallery unfamiliar limit in fold zero, and all arms missed recognition. Multiscale provided additional evidence on some previously accepted lookalikes. It merits testing as a selective check. These are dependent development results only.
