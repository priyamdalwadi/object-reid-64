# Local appearance interpolation on ABO

Pre-run review. [AlignedReID](https://arxiv.org/abs/1711.08184) finds paths between local descriptors. [DELG](https://arxiv.org/abs/2001.05027) combines global and local retrieval cues. Here band positions stay fixed. The path chooses how much of each enrolled face to use in each band.

Both protocol and feature reviewers approved this development comparison. For each query and candidate alone minimize summed log1p absolute differences over valid bands and four channels plus lambda times total absolute change in alpha across successive supported bands. Dividing the entire objective by valid band count has no effect. Compare global dual-gate scaled_score with lambda 0, 1 (primary), 4. Same canonical sign and center-first ties. Check constant paths, independent minima and face swap. Moderate smoothing might help asymmetric items. Free paths risk fitting unrelated products.

Same 64 bytes, two opposite faces, 387 development spins, domain_metric halves and four starts. Refit both smooth heads per arm and fold, original disjoint calibration with 823 raw cap and zero unfamiliar confidence passes. Report first and rolling 22-item galleries, path variation, rank, correct accepted at +/-90, wrong known, unfamiliar accepts and raw false pairs. Targets >=85%, both errors <1%, check folds separately. Repeated shifts are dependent. No independent data opened.

## Outcome

Global reproduced every prior row including both cutoffs. All arms had zero accepted wrong known. Mean path variation averages panel means over unique query-candidate pairs.

|Lambda|Mean variation|First correct /1408|First unfamiliar /1688|First pairs /66704|Rolling rank /68112|Rolling correct /68112|Unfamiliar folds /46632 and /45040|Raw pairs /3447136|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Global|0|1027|19|415|66857|48359|518 + 360|17908|
|0|1.750|1029|19|433|66759|48535|518 + 376|18876|
|1|0.067|1032|19|454|66709|48829|522 + 402|19536|
|4|0.006|1030|19|429|66807|48383|513 + 372|18458|

The primary change added 470 correct accepts (280 on pillows) but lost 148 first ranks. Its 924 unfamiliar accepts exceed the pooled limit of 916. No replacement. See [counts](band-path.csv).
