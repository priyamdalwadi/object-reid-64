# Do extreme color mixtures cause false accepts?

Two reviewers approved the development plan. [Soft-DTW](https://proceedings.mlr.press/v70/cuturi17a.html) motivates softening a discrete match. This is a weighted average across nine [segment](segment.md) candidates, without temporal alignment. Keep the segment folds, 64-byte records, order, valid bands, refits, gates, first and rolling comparisons and retrospective budgets. No new test products.

Reproduce padded and replacement controls. D is the sum of four mean log distances. For hard shrinkage choose the first minimum of D + 0.5 alpha squared in the registered grid. Soft variants average the 12 comparison features using stable softmax of -4 times either D or that penalized criterion. Penalties affect selection only. Finally append absolute alpha as one extra training input to the original unpenalized hard replacement. Both reviewers expect shrinkage to reduce accidental impostor fits but genuine asymmetry may be lost.

Audit rolling true candidates (correctly accepted versus missed) and actual unfamiliar winners (accepted versus rejected), including expected absolute alpha, endpoint mass and entropy in nats. Split records by mean absolute decoded half difference below two versus at least two across the 16 fields, including zeros. Check tie handling, finite values, parity and swapped enrollment. Keep >=85% correct at measured +/-90 degrees, both false rates <1%.

## Findings

[Implementation](mixture.py), [outcomes](mixture.csv), [rolling winner audit](mixture-winners.csv), [hindsight budgets](mixture-budget.csv). Both control counts and gates reproduced. All arms had zero accepted wrong known. The winner audit stores sums of expected absolute coefficient, endpoint mass and entropy. Divide by n after aggregation.

|Arm|First hits /1408|First unfamiliar /1688|First false pairs /66704|Rolling hits /68112|Eligible|Unfamiliar /91672|False pairs /3447136|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Pad|857|10|382|39409|57630|471|15510|45684|
|Replace|914|11|415|41878|61182|545|17908|47205|
|Shrink|899|11|430|41149|61211|527|18546|47407|
|Soft|894|11|411|40935|60901|482|17644|47314|
|Soft shrink|888|10|406|40610|60871|480|17490|47283|
|Learn|892|10|428|40703|61425|481|18502|47269|

All first-gallery unfamiliar accepts came from fold 0, where 10 or 11 of 856 exceeds 1%. Even the largest rolling reduction in unfamiliar accepts (65 for soft shrink versus replacement) cost 1268 hits.

The unrestricted selector chose an endpoint on 152/545 accepted unfamiliar searches (27.9%) versus 16840/41878 accepted genuine searches (40.2%). The earlier all-nonmate result failed to describe actual false accepts. The direction holds in both disagreement strata. Shrinkage brought endpoint shares down to 5.1% and 6.1% respectively without solving recognition.

Replacement accepted 38296/52580 genuine searches (72.8%) with small opposing differences but just 3582/15532 (23.1%) with larger differences. The latter accounted for 11950/26234 missed searches. Differences can reflect category, pose and segmentation. This association warrants a direct examination of asymmetric records. Keep the original replacement for development. Repeated shifts and reused development products preclude independent validation.
