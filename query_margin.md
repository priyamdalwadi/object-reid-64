# Transfer viewpoint changes from reference products

[Deep Visual Analogy-Making](https://papers.neurips.cc/paper_files/paper/2015/file/e07413354875be01a996dc560274708e-Paper.pdf) studies shared transformations. Here estimate the change from a single view to its two orthogonal views in projected space, using existing training products only.

Both agents reviewed before scoring. Freeze [bit_margin](bit_margin.md) .5 enrollment bytes. For each branch take the original unit query vector and weight opposite-development-half cardinal views by softmax cosine / .05. Each bank row has a residual equal to that row minus the normalized sum of its same-product +/-90 projected unit rows. Subtract the weighted residual at .5 (primary) or 1, compare subtracting .5 weighted bank vectors directly, and unchanged control. Normalize after subtraction, fail on near-zero. No query metadata, category, other probes or evaluation bank members.

Refit both smooth heads and original calibration cutoffs per arm. Same 387 products, four starts and two folds. Reviewers expect .5 residual to preserve identity better than centroid removal or full subtraction. Verify shared 64-byte records, control parity and report costs, effective neighbors, first and rolling metrics, cardinal and oblique. Require >=85% accepted at measured +/-90 and <1% each raw pair and unfamiliar errors. Development only.
