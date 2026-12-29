# Is the winner consistent with the other 21 entries?

Both reviewers approved this development study. Adapt [relative representations](https://arxiv.org/abs/2209.15430) to checking the winner of [assisted full](kiss_metric.md). Reuse its 48 training references from the four extra categories, distinct families throughout. No reference bank at inference. Keep every 64-byte fingerprint, rank and raw gate unchanged.

Encode the query temporarily for the new inputs only. For the winner and query, use the 21 other enrolled fingerprints as common references. As in [anchor profiles](anchor_profile.md), compute two bit cosines and four negative mean log absolute differences with unit offset on jointly supported bands. Compare profiles via six correlations and six mean absolute differences. Ignore unsupported peers in Lab, zero for empty or undefined statistics. Repeated items outside the active gallery cannot contribute.

Repeat [cue vote](cue_vote.md) category exclusions inside 240 training products. Refit centering, metric with the same 48 references, scaling and smooth head on retained panels. Train on all shifts and four starts of omitted panels. Positive iff a unique correct winner. Compare fixed top plus half gap, logistic on top and gap, then logistic with all twelve peer features added. Standardize, C=1 and weight 1/320 per search. No sampling. Require confidence strictly above all absent calibration winners on the original calibration panels, reject ties. Report all starts, first and rolling, rank, raw eligibility and errors. Separately compare confidence alone at a strict <1% absent budget in hindsight with atomic ties, no pair limit and no deployed threshold changes.

The raw gate may reject too many true matches for 85% recognition. This study measures incremental information for rejecting unfamiliar lookalikes. Preserve both <1% error targets. A single outlier can dominate calibration. No independent claims.

## Findings

The training labels included 42186 correct winners and 34614 other searches (34560 unfamiliar and 54 failed known), with no constant input. All control decisions, ranking and raw pair errors reproduced. The fixed raw gate admitted at most 56289 correct extra winners (82.64%), 1607 short of the required 57896 even with perfect confidence. Original eligibility was 11000 of 11088.

|Confidence|Original correct /11088|Original unfamiliar /10080|Extra correct /68112|Extra unfamiliar /251432|Extra first correct /704|First unfamiliar /2392|
|---|---:|---:|---:|---:|---:|---:|
|Fixed|9291|6|39032|1600|475|17|
|Learned top and gap|9513|6|40112|2025|480|26|
|Include peer agreement|8628|0|37542|1613|450|21|

All had zero wrong known accepts. Pair passes were 1408/454608 and 33286/6961856. The two-input model reached 85.80% on original but only 58.89% on extra. Its first extra galleries exceeded 1% absent accepts. Adding peer evidence lost 2426 and gained 936 hits versus fixed on extra groups.

Ignoring the raw gate and choosing confidence thresholds in hindsight under the same strict absent budget, peer evidence increased original hits from 10571 to 11023 versus fixed but decreased extra hits from 42408 to 41981. These are dependent comparisons on development data. The failure extends beyond the deployed calibration threshold. Keep the control. Both the pair admission step and the separation of unfamiliar probes need improvement.

Run [peer_check.py](peer_check.py) from CameraLab after kiss_metric. See [decisions](peer-check.csv) and [standalone confidence diagnostic](peer-budget.csv). No new independent test.
