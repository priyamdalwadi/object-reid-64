# Are separate gallery-group gates sufficient?

Two reviewers approved this development sensitivity check. Inspired by [group-conditional calibration](https://github.com/scikit-learn-contrib/MAPIE/blob/master/doc/content/conformal-prediction/conditional-guarantees.md), test separate cutoffs without assuming exchangeability or claiming conformal guarantees. Use frozen [within-panel](lookalikes.md) raw scores, same 64 bytes, 40 calibration and 42 evaluation spins per panel. The gallery group is given, never inferred from the incoming object's true label. No holdout.

Cross pooled and panel 0.4% nonmate floors with pooled one-ID and panel zero-ID maximum confidence rules. Include pooled zero-ID with both floors as a budget control suggested by both reviewers. Add panel pair floor with panel 0.85% unfamiliar exposures. Each panel has 68640 nonmates and 1440 unfamiliar searches allowing 274 and 12 passes respectively. Use all absent exposures independent of raw filtering, original unique winner policy and conservative ties. Report first and rolling, unique offenders, changed acceptance and threshold variation. The 40 calibration IDs per panel are too few for reliable extreme tails.

## Results

[Run local_gates.py](local_gates.py), [all seven settings and threshold values](local-thresholds.csv). Original pooled one-ID and zero-ID decisions reproduced.

| Pair floor | Confidence | First hits /264 | First unfamiliar /240 | Rolling hits /11088 | Unfamiliar /10080 | Affected IDs /252 | False pairs /454608 |
|---|---|---:|---:|---:|---:|---:|---:|
| Pooled | Pooled 1 |247|1|10180|57|6|2398|
| Panel | Pooled 1 |247|1|10180|57|6|1848|
| Pooled | Pooled 0 |221|0|8978|13|1|2398|
| Panel | Pooled 0 |221|0|8978|13|1|1848|
| Pooled | Panel 0 |240|4|9828|118|5|2398|
| Panel | Panel 0 |241|4|9846|118|5|1848|
| Panel | Panel exposures |260|5|10778|183|12|1848|

Panel floors ranged from -1.837 to 0.907. With the original pooled confidence, they reduced raw false pairs from 2398 to 1848 with identical final decisions. Sofa pair errors fell from 1144 to 506 but table errors rose from 528 to 770 of 75768. The pooled verification improvement did not hold uniformly.

Per-panel zero-ID confidence cutoffs ranged from 3.602 to 9.090. Compared with the equally strict pooled zero-ID control, local cutoffs recovered 868 hits with panel floors at the cost of 105 additional unfamiliar accepts. This exceeds the unfamiliar limit. Keep confidence pooled for future development. A local pair floor needs a labeled calibration group for each deployment and does not solve recognition on unseen categories. Prior independent results stand unchanged.
