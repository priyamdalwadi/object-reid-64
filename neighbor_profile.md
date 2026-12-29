# Is the proposed match similar to the same alternatives?

[Contextual image retrieval](https://openaccess.thecvf.com/content_cvpr_2017/papers/Zhong_Re-Ranking_Person_Re-Identification_CVPR_2017_paper.pdf) motivates matching neighborhoods. This is a confidence extension, not k-reciprocal reranking. Both reviewers approved before running. Replicate the [excluded fusion](excluded_fusion.md) eight-field model. Keep 64-byte records, unmodified ranking, 0.1% calibration pair allowance and cross-category fitting with the two-spin confidence rule. Recompute all eight excluded fits, check saved record hashes and every score. No independent access.

Compare 8 fields with 16 by adding Pearson correlation and top-three overlap fraction for each of four profiles. Compare each query and the winning template to exactly the same other 21 gallery templates. Use DINO cosine on 184 signs, SigLIP cosine on 128 signs (continuous query directions), negative average log1p absolute difference on 16 Lab/edge fields from mutually valid bands, and negative log1p absolute log2-aspect difference. Use common bands per triple. Exclude invalid alternatives within the profile. Break ties by gallery slot, use zero for correlations with degenerate centered norm below 1e-10, zero for both measures if fewer than three valid. Expect weak signals when alternatives are homogeneous.

Report fixed-floor paired changes, first and rolling. Separately compute both [label-aware bounds](excluded_odds.md) per model with pooled unfamiliar caps. Same >=85% accepted at catalog +/-90, both errors <1%. Repeated development searches. No per-object metadata in deployment beyond the fingerprint.

## Results

From CameraLab after excluded_cache.py run neighbor_cache.py then neighbor_profile.py. All eight cached scores and ordered enrollment hashes reproduced. [Search counts](neighbor-profile.csv), [cross-fitting audit](neighbor-profile-audit.csv) and [retrospective bounds](neighbor-profile-bounds.csv). First denominators 1408 and 1688. Rolling denominators 68112 and 91672. Raw errors unchanged at 614/66704 and 31306/3447136 respectively.

|Inputs|First correct / unfamiliar|Rolling correct|Unfamiliar|Wrong known|First hindsight|Rolling hindsight|
|---|---:|---:|---:|---:|---:|---:|
|Eight|1126 / 31|52874|1925|87|1136|51001|
|With profiles|1071 / 20|49666|1542|20|1142|50749|

Reject the change. Across rotating galleries it gained 156 correct decisions but lost 3364. It prevented 481 unfamiliar accepts while introducing 98 others. Hindsight optimizes on evaluation labels with strict pooled unfamiliar budgets of 16 and 916. Local pair-constrained and relaxed limits agreed. No holdout scored.
