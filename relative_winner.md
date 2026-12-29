# How do the nearest alternatives affect confidence?

Two agents reviewed this development experiment. Motivated by [pairwise preference learning](https://www.cs.cornell.edu/people/tj/publications/joachims_02c.pdf), use differences of visual comparison vectors to predict confidence without changing the retrieval order. Repeat the [same training and evaluation](winner_trust.md) with the original rule and the 19-feature winner model. To the latter append 15 inputs comparing the winner with the raw runner-up, 15 comparing it with the mean of all 21 losers, or both sets. Subtract alternatives from winner before fitting any scaler. Require all 22 comparisons valid. Use stable sort, breaking runner ties by later gallery position. Reject winner ties. No target-dependent choice of rival.

Keep the same category exclusions, weighting, L2, global pair floor and one-ID gate procedure. Verify both controls and unchanged pair errors and rank. Report paired changes and distinct offender shifts. Redundant channels may change effective regularization. No holdouts or extra per-object storage.

## Results

[Runner](relative_winner.py), [full counts](relative-winner.csv). Both controls reproduced. Rank and pairwise tests were untouched. First raw errors were 56/10824 and rolling 2398/454608. All methods had zero accepted wrong known IDs. The extra arithmetic takes a 15-vector sum and two subtractions per query with both additions, reading the existing 22 comparisons. The 49-input classifier has 1184 shared bytes for float64 scaling, coefficients and intercept.

| Confidence | First hits /264 | First unfamiliar /240 | Rolling hits /11088 | Unfamiliar /10080 | Distinct IDs /252 |
|---|---:|---:|---:|---:|---:|
| Original |247|1|10180|57|6|
| Winner 19 |255|2|10601|59|5|
| Runner |248|1|10340|39|5|
| Remaining mean |243|0|10222|12|3|
| Both |247|0|10287|9|3|

Adding both differences gained 40 and lost 354 correct decisions versus the 19-input head. It removed two offending identities without introducing new ones. It also recovered 107 net hits and removed 48 unfamiliar accepts versus the original rule. However, sofa recognition was only 1414/1848 and sofa pair passes stayed at 1144/75768. The classifier alone cannot fix that independent pair error.
