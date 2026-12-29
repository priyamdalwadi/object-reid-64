# Product retrieval descriptors in query calibration

[UNICOM](https://arxiv.org/abs/2304.05884) targets retrieval. Our [earlier test](unicom.md) predates the centroid bank and query adjustment. Two reviewers approved this development test. Reuse the verified normalized 512-coordinate UNICOM cache, original 224 bicubic preprocessing and all 6216 manifest hashes including references. Expect possible product gains, with weak transfer on thin views.

Compare cyclic, addition to query correction alone (primary), replacement of DINO in correction alone, and either replacement or equal unit DINO + UNICOM fusion throughout the DINO branch. Preserve total neural query input norm (equal unit branches, three equal encoders in correction-only addition). Center on original training views only. Refit all affected projections with trace over twice actual dimension as ridge and identical seed and shared Gaussian rows. Refit smooth heads and cyclic correction ridge .1. Verify original record and rank parity in correction-only arms and unchanged SigLIP and appearance bytes for all. Report paired changes, first and rolling, original calibration and hindsight separately. Same 387 development products, 64 bytes and +/-90, >=85% accepted and both errors <1%. No new validation.

## Results

[Counts](probe-encoder.csv), [gates](probe-encoder-audit.csv), [paired changes](probe-encoder-paired.csv). Control reproduced. Rolling denominators are 68112 known, 91672 absent and 3447136 pairs. First galleries use 1408 known and 1688 absent.

|Arm|First hits / unfamiliar accepts|Rolling hits|Unfamiliar accepts by fold|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|58224|877 + 750|6666|46|55455|
|Add|1220 / 26|58008|812 + 1084|8910|51|55243|
|Replace correction|1210 / 21|57568|796 + 776|5588|86|54875|
|Replace throughout|1150 / 29|54562|864 + 728|3124|37|53729|
|Fusion throughout|1192 / 17|56816|927 + 338|5610|6|55658|

Adding UNICOM to correction increased unfamiliar accepts by 269. Full fusion prevented 668 and added 306, losing 1408 net correct decisions. It reduced accepted known mistakes from 46 to 6 but missed both overall recognition and unfamiliar targets. Shared encoder cost is additional (see [extraction](unicom.md)). No method passed. These are dependent gallery rotations on reused development products.
