# Does the winner have distinctive cues?

[Lowe's nearest-neighbor ratio](https://www.robots.ox.ac.uk/~vgg/research/affine/det_eval_files/lowe_ijcv2004.pdf) uses a rival to assess local match ambiguity. Here compare each of 30 similarity fields of the winning object against the mean for its closest 3 rivals (primary), closest 1 or all 21. This differs from [peer correlations](peer_check.md) and [external cohorts](tail_cohort.md).

Both reviewers favor three to reduce noise. Rank all 22 entries by primary score, stable gallery order for ties, exclude winner. Train spread logistic with these added standardized terms on original training winners only using winner_quality weights and deleted offsets. Apply to reranked all96_scaled winners and their new rivals. Risk of distribution shift. Check [cue_products](cue_products.md) control, identical bytes, raw scores and rank, paired errors by reranking switch. Independently recalibrate gates as before. Same 387 development products, first and rolling 22-item galleries, +/-90 degrees, >=85% accepted correct, both errors <1%, 64 bytes per record. No fresh test.

## Results

[Counts](rival-fields.csv), [threshold audit](rival-fields-audit.csv), [paired changes](rival-fields-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|all96_scaled_spread_1|1213 / 21|58100|1212|4576|70|57506|
|top1|1235 / 22|59163|1426|4576|84|58314|
|top3|1237 / 23|59362|1471|4576|91|58110|
|top21|1232 / 25|59220|1590|4576|89|57688|

Run rival_fields.py from CameraLab. [Training](rival-fields-fit.csv). The primary adds 1262 hits and 259 unfamiliar accepts. Pair passes unchanged. Neither deployed gate passes. Top1 and top3 exceed 57896 hits under separate hindsight error limits in aggregate, but fold 0 still falls short even then. Hindsight cutoffs cannot be deployed as validation. Next test calibration transfer without using evaluation scores.
