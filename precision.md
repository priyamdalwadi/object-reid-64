# Where does compression cost recognition?

Two reviewers checked this development comparison. [Super-Bit LSH](https://proceedings.neurips.cc/paper_files/paper/2012/hash/072b030ba126b2f4b2374f342be9ed44-Abstract.html) motivates orthogonal columns. Our continuous query and learned verifier differ from its hashing setup. Follow [fixed smooth transfer](fixed_transfer.md) on ten previously studied panels, keeping training means, normalized two-view pooling, Lab fields and 15 matching features. Refit smooth scoring and both calibration gates for each representation. Check baseline and separate fitted outcomes from [retrospective limits](gate_limit.md).

Use the original seed-2026 float32 Gaussian columns (256 DINO, 128 SigLIP). Thin QR in float64, choose signs giving positive R diagonal and deploy float32. Compare original signs, orthogonal signs, half-width orthogonal signs and two-bit orthogonal codes on the first half of each orthogonal basis. For two bits normalize each projected branch at its reduced width, encode nonnegative sign and magnitude at least one over square root of that width. Decode magnitudes 0.5 and 1.5 and normalize before cosine. Sign codes use unit-length signed vectors. Continuous queries always use the same subspace as enrollment. Require nonzero normalized vectors and check actual packed storage.

For diagnosis only store float32 vectors before projection, after Gaussian, after orthogonal and after half-width orthogonal projection. All include the original 16 appearance bytes. These exceed the memory budget and are neither candidates nor theoretical upper bounds. Fixed projection seeds and refitted thresholds can create chance differences. Measure branch score errors relative to unprojected cosine.

Run projection_depth.py from CameraLab. The earlier precision.py study is unrelated.

## Results

[Counts and retrospective limits](precision-study.csv) and [projection errors](precision-stats.csv). The original control reproduced the reference bytes, comparison features, thresholds and counts. Each row uses a separate fitted model. Only rows of 64 bytes or less meet the memory constraint.

| Encoding | Bytes | Original hits /11088 | Extra hits /17028 | Extra unfamiliar /62858 | Extra false pairs /1740464 |
|---|---:|---:|---:|---:|---:|
| Gaussian signs |64|9218|9593|596|8514|
| Orthogonal signs |64|9077|9446|518|8118|
| Half signs |40|8770|9178|469|6930|
| Half two bits |64|9267|9609|620|6094|
| Full float |6160|9615|9890|689|7238|
| Gaussian float |1552|9451|9677|647|7106|
| Orthogonal float |1552|9463|9679|657|6732|
| Half float |784|9149|9471|570|5698|

Full neural precision gained just 297 extra correct accepts (1.74 percentage points) and added 93 unfamiliar accepts versus the original. It still used the same pooled appearance and linear verifier. It ranked 16797 of 17028 extra known queries correctly, yet even separate hindsight gates fell short for all four extra categories. Increasing precision alone is insufficient here. This comparison cannot establish whether different pooling, features or scoring would close the gap.

The two-bit layout gained 431 hits over half signs and 16 over original signs, at the cost of 24 more unfamiliar accepts than original. Its 620/62858 unfamiliar rate barely clears the pooled threshold. No deployment recommendation. The equal-panel mean of matched-pair cosine RMSE over extra groups fell from 0.171/0.192 for half signs to 0.056/0.072 for two bits (DINO/SigLIP). RMSE includes sign shrinkage before refitting. In the stats file, batch 0 is training, 1-6 calibration, 7-12 original evaluation, 13-16 extra evaluation in manifest order. Active float32 projection storage is 1179648 bytes at full projected width, 589824 for half width and zero for unprojected vectors. Shared feature extractors and training means are separate.
