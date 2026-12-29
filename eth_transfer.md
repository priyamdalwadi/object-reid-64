# Frozen ETH-80 transfer protocol

Two reviewers approved the design and checked the scoring implementation before image access. Use [ETH-80](position_check.md) cropped256 supplied masks and the [preselected](relative_shape.md) canonical constant model, ALOI fold 0. Freeze all fit and support data, pair threshold 0.9070892643001818 and half-gap threshold 3.9689589898670428. Recreate and check development gates and counts before decoding. No target fitting, model routing, test threshold changes or exclusions. Codes retain 64 bytes including two constant bytes. Shared encoders, corrections, references and temporary buffers are additional.

Use all 80 folder identities. Sort by SHA256 of exact folder name within each category, interleave alphabetically ordered categories ten times. Use inclination 090 with labeled azimuth 000 and 180 for enrollment and 090 and 270 separately as quarter-turn queries. These are dataset labels, not independently measured camera precision. Mask polarity follows majority border background. Keep invalids as failures and reject ties. Mixed galleries contain 2 or 3 objects of every category. Report same-category nonmate comparisons and unknown errors by winning category after ranking only. No category filtering.

Primary first 22 enrollments need at least 38/44 correct, at most 1/116 unfamiliar and 34/3476 false pairs. Also require 2992/3520, at most 92/9280 and 2780/278080 across all 80 shifts. One shift has 396 same-category and 3080 other nonmate pairs. Fixed-gallery 95% percentile intervals use 10000 paired ID draws within role and category with seed 2026. Small strata, only 58 first-gallery unfamiliar IDs and overlapping shifts limit precision. Report failures unchanged.

## Results

[Run eth_transfer.py](eth_transfer.py) from CameraLab with the verified archive after [the development study](relative_shape.md). [Counts](eth-counts.csv), [categories](eth-classes.csv), [first-gallery intervals](eth-intervals.csv). All 320 views had nonempty masks. No mask inversions or canonical fallbacks. Fold 0 gates and both development summaries reproduced before image decoding. The frozen CSV and executed half-gap threshold end in 0428. The original prose used 0423 after a CSV reader rounded one floating-point step differently. Corrected above. No decision differed under the two representations. A second count from the saved scores in original ID order reproduced all four totals below.

| Gallery | Correct accepted | Unfamiliar accepted | False pairs | Wrong known |
|---|---:|---:|---:|---:|
| First |27/44 (61.36%)|19/116 (16.38%)|386/3476 (11.10%)|1|
| All shifts |2075/3520 (58.95%)|1269/9280 (13.67%)|34452/278080 (12.39%)|26|

Both checks failed. First-gallery bootstrap intervals were 54.55-68.18% correct, 9.48-23.28% unfamiliar and 10.30-11.94% pair errors. Among enrolled queries 38/44 ranked first, with 11 of those rejected by confidence. Twelve of 22 objects matched from both sides. The 19 unfamiliar accepts involved 13 objects. All 19 matched the same category. Nonmate pair errors were 252/396 within category and 134/3080 across categories. Across shifts all 1269 unfamiliar accepts were within category.

The mixed-gallery ranking and verification tasks differ. Knowing which candidate is closest does not establish whether it is present. For example, dogs ranked first on all 440 repeated known trials but only 103 were accepted. Tomatoes had 408 correct accepts but 424/1160 unfamiliar accepts. Future work should fit on visually similar within-category negatives with separate calibration identities. Keep ETH-80 closed for independent claims after this result. No tuning here. The transfer changes data source, category composition, resolution and crop style together. It cannot isolate a causal camera effect.
