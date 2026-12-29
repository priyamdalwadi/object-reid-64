# Smaller maps for the query reference bank

Two reviewers approved this ALOI development study. [Channel quantization](https://arxiv.org/abs/1806.08342) and [adaptive score normalization](https://ieeexplore.ieee.org/abstract/document/10890182) motivate a compact version of the [cross-fitted query bank](bank_shift.md). Freeze PP16 native and PP16 nested relative including majority geometry, 64-byte enrollments, four disjoint 32-record supports and the same two-way ID30 scores. No reserve use.

For each query only, subtract the setup side mean after common preprocessing. Fuse the fold map and pulse basis by matrix multiplication into 768 by 64 float32 weights. A scalar normalization before the basis cancels under the final unit normalization. The original re-addition and subtraction of the same mean can leave roundoff. Verify valid inputs, direction drift, score error, top-four overlap and replay of dense control decisions. Require fused maximum valid support logit drift below 0.0001 before testing symmetric int8 weights with per-column float32 max absolute value divided by 127, scale one for zero columns, nearest even, no -128. Store no extra bias. Report shared storage and temporary expansion separately. This is a query-bank study, not quantization of the whole system.

For dense, fused and int8 subtract 0.25 times the mean best 1, 2, 4, 8 or 16 valid support scores, or mean of the four separate block maxima. Use zero with insufficient valid scores or missing block. Keep 0.25 setup maximum and first-gallery 24 and half-gap calibration per arm. Compare ranks, ties, offsets, gates, first and rolling counts, panel errors and time. A smaller neighborhood may penalize accidental matches while the block rule may overrepresent weak references. Changes on repeated shifts are descriptive.

## Results

Run [compact_bank.py](compact_bank.py) after bank shift from CameraLab. [Counts and gate changes](compact-bank.csv), [projection and timing checks](compact-bank-cost.csv). Both dense control counts reproduced. Fused float32 maximum direction L2 drift was 5.06e-7 and maximum absolute reference score drift 6.71e-7. Int8 maximums were 0.00959 and 0.01118. Mean absolute int8 reference error was 0.00172 and top-four overlap averaged 99.873%. Mean absolute top-four offset drift was 0.000928. No known hit or unfamiliar acceptance changed versus the corresponding dense rule. Ranks and ties stayed fixed. Raw thresholds changed by up to 0.000928 and confidence by 0.001293. Three rolling arms each gained 22 false pair exposures.

| PP16 int8 | Neighbors | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---|---:|---:|---:|---:|---:|
| Native |1|114|9|15694|944|9812|
| Native |2|113|8|15670|948|9834|
| Native |4|113|6|15617|873|10010|
| Native |8|113|6|15604|896|9350|
| Native |16|113|6|15566|898|9416|
| Native |Blocks|112|6|15527|817|10120|
| Nested relative |1|114|9|15694|1072|9042|
| Nested relative |2|114|9|15746|1064|8932|
| Nested relative |4|114|8|15691|965|9812|
| Nested relative |8|114|7|15616|971|9350|
| Nested relative |16|113|7|15594|1031|9526|
| Nested relative |Blocks|113|5|15574|944|9592|

Native top one fell 14 rolling hits short and exceeded the first unfamiliar allowance by two. Its unfamiliar panel counts were 502, 59 and 383 per 33040. Nested top two exceeded the rolling unfamiliar limit by 73. All arms had 15 wrong known accepts. None passed all criteria.

Auxiliary query weights for native fell from 20447232 bytes to 1572864 float32 or 395264 int8 including 2048 bytes of scales. Nested adds 128 bytes for levels in each case. The packed support bank remains 8192 bytes. Each evaluated object still has 64 bytes. Common means, base model, metadata and workspace are separate. The benchmark keeps the dense models for controls and materializes intermediates. Int8 expands one 768 by 64 matrix at a time in 196608 temporary bytes for floating point multiplication. This is a stored parameter comparison, not measured peak RAM. Timings averaged 71.5 ms dense, 43.5 ms fused and 42.5 ms int8 for 280 probes, including direction checks and reference scoring, excluding fitting, common preprocessing and main gallery matching. PC only. No reserve use.
