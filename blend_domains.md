# Frozen transfer checks on earlier development datasets

Both reviewers approved. Evaluate the [mix0.25](margin_blend.md) models separately using [frozen gates](blend_transfer.md) and verify both calibration and original development counts. No training, selection or calibration on these transfer results. Report 64-byte records and separate shared-model caveat. These checks reuse earlier data and do not replace independent tests. Credit [ABO](abo.md) and [NiVe1303](vehicle-benchmark.md).

- 22 original office chairs in manifest order, enroll 0 and 180 and separately probe +/-90. Known only, 21 wrong pairs per probe. Report family overlap. No unfamiliar rate.
- 60 sneaker listings in manifest order, enroll indices 0 and 2. Probe 1, 3 and 4 once per cyclic 22-ID gallery, first and rolling. Mask duplicate packing slots. These are listing identities and unknown angles.
- Reuse mixed camera NiVe test selection. Divide 300 known in original order into blocks of 22, padding last gallery with first eight known records. Duplicate the sole gallery view per record, forcing zero opposing-view disagreement. Pair one known and one absent probe per slot, masking eight padded slots. Never enroll absent IDs. Verify 300 of each query type, 21 nonmates per known and 22 per absent. Different gallery size than the earlier benchmark. No angle claim.

Keep every real probe including crop fallbacks. Report recognition, top rank, raw eligibility, wrong known, unfamiliar and pair rates. Same >=85% correct and both <1% criteria where measurable. Repeated views are dependent.

## Results

Run blend_domains.py from CameraLab. Both frozen models reproduced their development results. All 1288 images passed integrity checks with zero crop fallbacks. The chair set shared zero spin IDs and one linked family with the earlier 1167-product pool. Each record is 64 bytes. Neural encoders, the reference bank, weights and working memory are shared overhead.

Fold and data | Top 1 | Raw eligible | Accepted correct | Wrong known | Accepted unfamiliar | False pairs
---|---:|---:|---:|---:|---:|---:
0 chairs | 44 | 44 | 43/44 | 0 | unavailable | 92/924
1 chairs | 44 | 44 | 42/44 | 0 | unavailable | 56/924
0 sneakers first | 55 | 21 | 11/66 | 0 | 1/114 | 2/3894
1 sneakers first | 53 | 26 | 23/66 | 0 | 3/114 | 3/3894
0 sneakers rolling | 3036 | 1526 | 770/3960 | 7 | 83/6840 | 418/233640
1 sneakers rolling | 3106 | 1841 | 1605/3960 | 67 | 382/6840 | 1188/233640
0 vehicles | 54 | 10 | 0/300 | 1 | 2/300 | 26/12900
1 vehicles | 54 | 13 | 1/300 | 2 | 3/300 | 28/12900

No dataset meets all criteria. Both models rank all chair queries correctly but the raw comparison accepts too many other chairs. Sneaker and vehicle rank alone is below 85% on rolling or block searches. Changing thresholds alone cannot solve those cases. These two tasks also change capture conditions and enrollment, so the results do not isolate a cause or measure quarter turns.
