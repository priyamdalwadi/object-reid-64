# Frozen transfer checks on earlier development datasets

Both reviewers approved. Evaluate the [mix0.25](margin_blend.md) models separately using [frozen gates](blend_transfer.md) and verify both calibration and original development counts. No training, selection or calibration on these transfer results. Report 64-byte records and separate shared-model caveat. These checks reuse earlier data and do not replace independent tests. Credit [ABO](abo.md) and [NiVe1303](vehicle-benchmark.md).

- 22 original office chairs in manifest order, enroll 0 and 180 and separately probe +/-90. Known only, 21 wrong pairs per probe. Report family overlap. No unfamiliar rate.
- 60 sneaker listings in manifest order, enroll indices 0 and 2. Probe 1, 3 and 4 once per cyclic 22-ID gallery, first and rolling. Mask duplicate packing slots. These are listing identities and unknown angles.
- Reuse mixed camera NiVe test selection. Divide 300 known in original order into blocks of 22, padding last gallery with first eight known records. Duplicate the sole gallery view per record, forcing zero opposing-view disagreement. Pair one known and one absent probe per slot, masking eight padded slots. Never enroll absent IDs. Verify 300 of each query type, 21 nonmates per known and 22 per absent. Different gallery size than the earlier benchmark. No angle claim.

Keep every real probe including crop fallbacks. Report recognition, top rank, raw eligibility, wrong known, unfamiliar and pair rates. Same >=85% correct and both <1% criteria where measurable. Repeated views are dependent.
