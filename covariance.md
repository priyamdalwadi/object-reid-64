# Do local features that vary together survive a quarter turn?

Two reviewers approved this development experiment. [Compact bilinear pooling](https://openaccess.thecvf.com/content_cvpr_2016/papers/Gao_Compact_Bilinear_Pooling_CVPR_2016_paper.pdf) motivates second-order features. Unlike the earlier [random products](words.md), use full within-image covariance in a small learned basis.

Repeat [patch statistics](patch_stats.md) masks and unit DINOv2 tokens at blocks 6 and 12 over the same 6024 photographs. Use only the 960 training views for PCA, sampling up to 16 foreground patches per image without replacement with seed 2026. Fit separate 32-dimensional bases without whitening. Compute population covariance after projection on all supported patches in each image. Flatten the upper triangle with off-diagonal multiplier sqrt(2), take signed square root and normalize. Use first unit basis vector for fewer than two patches or transformed norm below 1e-8. Count by angle, narrowness and category. Shared fallback may create spurious matches.

Compare original global CLS, each covariance alone and each concatenated with equal unit CLS then normalized. Each gets its own centered 256 Gaussian signs (seed 2026), retaining SigLIP and Lab bytes. Projection dimension changes are a confound. Verify CLS, suffix parity, 64 bytes and control counts. Same smooth fit and separate calibration as patch statistics, original and extra development panels, first and rolling shifts. Test >=85% correct accepted at measured +/-90 degrees and both unfamiliar accept and raw mismatch rates <1%. Fusion may retain shape cues that covariance loses, particularly on plain surfaces. No fresh validation or device timing claims.

## Results

Development only. Counts include dependent gallery shifts.

|DINO descriptor|Original hits /11088|Extra hits /68112|Extra absent accepts /251432|Extra false pairs /6961856|Extra rank first /68112|
|---|---:|---:|---:|---:|---:|
|CLS control|9218|41023|2102|40106|65030|
|Covariance 6|8782|39341|1971|38874|65002|
|Covariance 12|8950|39245|1806|40304|64984|
|CLS plus covariance 6|9119|40497|2033|43560|65054|
|CLS plus covariance 12|9052|39918|1934|40326|64981|

No improvement in correct acceptance on either group. Block 6 fusion gained 24 correct rankings versus control but lost 526 correct accepts and added 3454 raw pair errors. Its first extra galleries also declined from 482 to 476 of 704 with unchanged 20/2392 absent accepts. All four variants eliminated the seven wrong known accepts, at the cost of rejecting more genuine queries. No promotion.

Each PCA used 15120 training patches, retaining 83.71% and 64.02% variance respectively. Minimum support was two patches, with zero fallbacks on 6024 images. Recomputed CLS minimum cosine 0.99999976, masks matched prior patch counts, original control replicated, and SigLIP/Lab bytes stayed fixed. Extraction including training subset pass took about 90 seconds on the local GPU. No independent claims.

Run [covariance.py](covariance.py) from CameraLab after patch_stats. See [all decisions by group](covariance.csv) and [support audit](covariance-support.csv).
