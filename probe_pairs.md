# Which unfamiliar searches drive errors?

Two reviewers approved a frozen [cyclic](probe_gallery.md) audit. As in [Doddington et al.](https://www.isca-archive.org/icslp_1998/doddington98_icslp.pdf), check concentration rather than assuming interchangeable searches. Verify original counts at stored thresholds. Count directed pairs, reciprocal pairs, distinct query hashes, multi-start pairs and exposure counts when source is absent and destination enrolled. Report top-five share and pooled rate within affected pairs, which is selection biased.

For unfamiliar accepts compare the winner's corrected raw score to the absent mate hypothetically available at the same start. Separate ties. Keep observed winners and thresholds fixed, and count correct known and unfamiliar accepts relying on the half-gap bonus. Break results down by category, fold and crop width below half height. No refit of cutoffs, exclusions or independent data. The gallery does not see absent mates. Same 64-byte records and +/-90 probes.

## Outcome

[Breakdown](probe-pairs.csv) and [concentration](probe-pairs-summary.csv). All first and rolling decisions reproduced. There were 1627 unfamiliar accepts from 54 source products, 50 winning records, 183 query image hashes and 57 directed pairs. Of these, 29 pairs repeated across starts and 14 unordered pairs appeared in both directions. The five most frequent directed pairs contributed 416 (25.57%). The affected pairs failed on 1627/7008 opportunities out of 2016784 total directed opportunities. They were selected because they had errors. These counts cannot establish physical duplication.

For 1359 accepts the absent mate would have scored higher on raw similarity. For 268 the false winner scored higher and none tied. At fixed cutoffs 1487/1627 false accepts relied on the gap bonus, but so did 26646/58224 genuine hits. Removing that bonus without refitting would leave only 31578 hits. The 80/1627 false accepts on thin views refer to image crop proportions, not measured angles. All probes remain measured quarter turns.
