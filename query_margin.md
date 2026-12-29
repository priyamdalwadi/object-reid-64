# Transfer viewpoint changes from reference products

[Deep Visual Analogy-Making](https://papers.neurips.cc/paper_files/paper/2015/file/e07413354875be01a996dc560274708e-Paper.pdf) studies shared transformations. Here estimate the change from a single view to its two orthogonal views in projected space, using existing training products only.

Both agents reviewed before scoring. Freeze [bit_margin](bit_margin.md) .5 enrollment bytes. For each branch take the original unit query vector and weight opposite-development-half cardinal views by softmax cosine / .05. Each bank row has a residual equal to that row minus the normalized sum of its same-product +/-90 projected unit rows. Subtract the weighted residual at .5 (primary) or 1, compare subtracting .5 weighted bank vectors directly, and unchanged control. Normalize after subtraction, fail on near-zero. No query metadata, category, other probes or evaluation bank members.

Refit both smooth heads and original calibration cutoffs per arm. Same 387 products, four starts and two folds. Reviewers expect .5 residual to preserve identity better than centroid removal or full subtraction. Verify shared 64-byte records, control parity and report costs, effective neighbors, first and rolling metrics, cardinal and oblique. Require >=85% accepted at measured +/-90 and <1% each raw pair and unfamiliar errors. Development only.

## Results

The .5 enrollment control reproduced, including gates. Every method used the same bytes and had zero wrong known accepts. [Counts](query-margin.csv) and [bank diagnostics](query-margin-bank.csv).

|Query|First correct /1408|First unknown /1688|First pairs /66704|Cardinal + oblique correct /68112|Unknown folds /46632 and /45040|Rolling pairs /3447136|
|---|---:|---:|---:|---:|---:|---:|
|Control|1023|13|289|22602 + 25759|325 + 439|13090|
|Half residual|1028|14|302|22640 + 25849|331 + 450|13464|
|Full residual|1031|14|303|22677 + 25876|337 + 434|13684|
|Half centroid|1010|9|170|21940 + 25721|345 + 241|6666|

The primary gained 128 hits but added 17 unfamiliar accepts. Full residual gained 192, while centroid cut raw false passes by 6424 at a cost of 700 hits. Its raw screen leaves only 56545 correctly ranked eligible, below the required 57896. No passing model. Equal known denominators by orientation group. Shifts are dependent.

Effective reference images averaged 19.4-20.7 DINO and 13.9-14.6 SigLIP. All residual norms exceeded .91, centroid norms exceeded .51. At query time the centroid uses 1966080 or 1996800 shared bytes. Precomputed residuals double this. Both updates add 491520 or 499200 multiply-accumulates per probe plus two softmaxes, excluding normalization and the existing encoder. No physical timing measurement.
