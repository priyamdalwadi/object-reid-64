# Calibration within an appearance group

Two reviews approved a development-only check following [domain drift calibration](https://ieeexplore.ieee.org/document/9577789/) and [gallery calibration](gallery_cal.md). No validation or unused ALOI objects. Reproduce the [asinh 25% maximum](score_mix.md) development scores and first-gallery gates, 64 bytes per object. Keep all model fits, corrections and ranks unchanged.

Within each of three 140-object development panels evaluate even and odd local indices separately, both directions per ID. For held parity p, take the opposite parity from the same panel and from the usual external calibration panel scored with the same model. Construct 70 separate cyclic shifts of 22 enrollments and 48 unfamiliar objects in each half. Compare the original external first-gallery gates, external half, same-panel half and equal exposure pool of both calibration halves. The pool has twice the observations. Never mix their galleries or average cutoffs.

Allow floor(24 N / 6116) raw nonmate pairs and independently floor(2 M / 236) unfamiliar top plus half-gap scores out of N pairs and M absent probes, respectively. Set each threshold just above the first over-budget score. Keep invalids in denominators and reject tied winners. Check prior counts and record paired changes, rank, both errors, first and rolling totals for both splits. Matching the appearance group may reduce threshold drift, but small samples and repeated identities can cause large variation. Diagnostic only.

## Results

[Runner](group_cal.py) and [counts by held parity](group-cal.csv). Original 140-ID replay matched before subdivision. Frozen rank checks passed for each test block. No wrong known accepts. Each row combines six evaluation halves, so the denominators differ from the full-panel studies.

| Source | First hits /264 | First unknown /576 | First pairs /18216 | Rolling hits /18480 | Rolling unknown /40320 | Rolling pairs /1275120 |
|---|---:|---:|---:|---:|---:|---:|
| Original |227|8|72|15714|428|4356|
| External half |203|5|76|13313|257|4510|
| Same group |219|11|87|15263|488|4972|
| Pooled |211|4|83|14316|217|4642|

Same-group gates gained 275 and lost 726 correct accepts across shifts. On panel 1 they gained 247 net but increased unfamiliar accepts from 30 to 128. Panel 2 lost 599 hits. Pooling both calibration sources reduced unfamiliar accepts at the cost of 1398 net hits. No gate choice met both pooled recognition and unfamiliar targets across shifts. The original gates also failed unfamiliar rejection on these galleries. Do not substitute thresholds on the completed validation.
