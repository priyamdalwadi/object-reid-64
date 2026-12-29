# Predicting whether the highest-scoring object is correct

Two agents reviewed this ABO development study. [Open-set identification](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w6/papers/Gunther_Toward_Open-Set_Face_CVPR_2017_paper.pdf) and [gallery-aware uncertainty](https://arxiv.org/abs/2408.14229) motivate a second stage that decides whether to accept the winner. Use the original [disjoint roles](lookalikes.md), 64-byte records and [pooled within-panel head](identity_gate.md) only. No independent data or new per-record fields.

For confidence training use only 40 training IDs per panel. Leave each category out in turn, holding all three chair panels together. Recompute means, fixed projections, pair standardization and within-panel logistic fits from remaining categories. On each excluded training panel score all 40 cyclic 22-ID galleries. Use both sides and all spins uniformly before class balancing. Chair panels contribute half the rows. Predict unique correct winner versus all other cases including unfamiliar and wrong-known, before raw gating. Use logistic regression with balanced classes, training standardization and C=1 with sample weights scaled to total 240 before class balancing. Compare top and gap, then append population mean and SD of the 21 remaining scores, then also append the winner's 15 original pair features. No query labels enter features. Compare to the original top plus half-gap. Unseen category score scales and correlated rows may hurt transfer.

Use the same full-training matcher and global pair threshold throughout. Recompute the one-ID maximum gate per confidence model on the separate calibration role, independent of pair gating. Require unique top, pair floor and confidence; no reassignment. Verify original parity, rank and raw errors, and report raw-only hit ceiling, first and rolling counts, distinct offenders and per-panel changes. Evaluation remains exploratory.

## Results

[Run winner_trust.py](winner_trust.py) in CameraLab after the original catalog setup. [Counts by panel](winner-trust.csv). Training yielded 10533 correct unique leaders among 19200 correlated trials. The original decision counts reproduced. All confidence models shared the same rankings and raw pair errors (56/10824 first, 2398/454608 rolling), with no accepted wrong known identities. The raw-only correct ceiling was 263/264 and 11027/11088.

| Confidence | First hits /264 | First unfamiliar /240 | Rolling hits /11088 | Unfamiliar /10080 | Distinct offenders /252 |
|---|---:|---:|---:|---:|---:|
| Original |247|1|10180|57|6|
| Learned top and gap |240|1|9969|52|6|
| Add remaining score moments |241|1|9844|47|6|
| Also add winner comparisons |255|2|10601|59|5|

The 19-feature rule gained 427 hits and lost six across rotations. It improved all six groups, including sofas from 1366 to 1558/1848 (84.31%). The two first unfamiliar errors were one object's two directions. Tables and lamps exceeded the rolling unfamiliar limit with 33 and 18 of 1680 respectively. These results are exploratory. The classifier reads existing comparisons without another image pass. A float64 scaler, coefficients and bias for 19 inputs use 464 shared bytes excluding framework overhead.
