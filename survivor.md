# Training the verifier on convincing wrong winners

Two reviewers approved all arms. [Hard example mining](https://arxiv.org/abs/1604.03540) motivates an offline sampling test. Unlike [conditional calibration](conditional.md), only verifier training changes.

Reuse [assisted full with wider gate](visibility.md) and [category cross-fitting](peer_check.md). Keep all positive training searches. Within each of six omitted training panels across all starts, retain all negatives or the highest raw-scoring 10% or 2% of negative winners, including unfamiliar and incorrect known. Round counts up and retain all cutoff ties. Restore each panel's original negative mass by uniform reweighting, with original 1/320 weight per search before mining. Report distinct source and winning IDs and wrong known counts. Severe mining may overweight repeated lookalikes.

Fit standardized C=1 logistic confidence on top and gap or append 15 unscaled winner inputs before standardization. Fit standardizer on all out-of-fold training searches. Use the same assisted ranking, 64-byte fingerprint, 1441 of 411840 calibration pair cap, and confidence strictly above all absent calibration winners per arm. Reproduce prior control counts, rank, raw pair errors and eligibility. Include every direction, first and rolling results. Require >=85% correct accepted at +/-90 degrees and <1% each absent accepts and false pairs. Separately compute retrospective confidence hits at strict <1% absent rate with raw gate intact, intact ties and full denominators. No new independent data.

## Results

Control counts reproduced. Rolling results are correlated. The final column uses extra labels to set an optimistic confidence threshold under the same strict unfamiliar budget with raw filtering unchanged. It is diagnostic only.

|Negative fraction / inputs|Original hits /11088|Original absent /10080|Extra hits /68112|Extra absent /251432|Extra diagnostic hits|
|---|---:|---:|---:|---:|---:|
|All / 2|9513|6|40112|2050|41825|
|10% / 2|9232|6|38782|1524|42585|
|2% / 2|9662|23|40672|2387|41076|
|All / 17|8729|0|36994|1362|43257|
|10% / 17|7600|0|32982|1347|43048|
|2% / 17|6664|0|30619|1661|38267|

All kept raw passes at 1870/454608 original and 46156/6961856 extra with zero wrong known accepts. The largest extra calibrated hit count (59.71%) gained 560 net but also added 337 unfamiliar accepts. Its first galleries had 484/704 correct and 41/2392 unfamiliar (1.71%). Even in hindsight that head trailed the two-input control at matched budget. All negatives plus 17 inputs gave 63.51% in hindsight but only 36994/68112 under actual calibration.

The 2% tail retained 723 of 34614 negative searches, including 25 of 54 wrong known. Each panel contributed only 2 to 6 source IDs. One supplied 83 of 127 retained table searches. The 10% tail had 8 to 16 sources per panel and kept all 54 wrong known. Severe mining sacrificed diversity. No promotion or independent validation.

Run [survivor.py](survivor.py) after visibility from CameraLab. [Decisions by start](survivor.csv), [mining audit](survivor-mining.csv), [equal budget](survivor-budget.csv).
