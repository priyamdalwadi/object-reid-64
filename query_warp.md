# Query-only aspect sensitivity

Two reviewers approved this ALOI development test. [Test-time aggregation](https://arxiv.org/abs/2011.11156) and the [earlier warp experiment](warp.md) motivate testing score stability across aspect changes. Freeze PP16 native, majority, extra endpoints, [int8 cross-bank top one](compact_bank.md), candidate max, quarter weights, first 24 and half-gap gates. Keep all enrollment, gallery and reference bytes unchanged.

Use the three [cached inputs](warp_extract.py) at native width, half and double from a single real query, with identical setup centering and map. Keep native scores, appearance and geometry. Compare no addition with appending two features, one per neural branch, using either mean, max, min or range over the three compensated clipped similarities for that candidate. Apply throughout held training, setup-side corrections, all four reference folds and calibration and evaluation. Fail on nonfinite data, retain original availability, fit ID30 and thresholds per rule. No reserve.

Check native counts, saturation, paired changes, aspect-change strata, directions, rank switches and false matches. Maximum can reward impostors and minimum can reject narrow sides. Extra passes cannot expose occluded surfaces. The experiment uses cached features and needs two extra network passes per incoming image in operation.
