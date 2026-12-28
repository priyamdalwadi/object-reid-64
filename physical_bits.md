# Physical neural precision comparison

Both reviewers approved five development arms. Use [angle fit full](angle_fit.md), the original angles, frozen setup transforms and validity rules, 128 training identities and unchanged per-arm fitting and first-gallery calibration. Compare the exact 160/96 DINO/SigLIP sign control, 224/128 signs, both widths with orthogonalized projections and native float32 pooled neural cosine. Use existing seed 2026 matrices and nested prefixes after optional reduced QR on the full matrix with positive R diagonal. [Super-Bit](https://papers.nips.cc/paper_files/paper/2012/hash/072b030ba126b2f4b2374f342be9ed44-Abstract.html) motivates decorrelation. Our asymmetric [sign-full](https://arxiv.org/abs/1805.00533) comparison keeps continuous projected probes.

Keep 20 active auxiliary bytes (12 photometric, two compensation, six geometric). Short signs need 12 padding bytes, wide signs none. Native float32 uses four bytes per coordinate plus 20 and is diagnostic only. Apply identical compensation and clipping to all arms. Report first and overlapping galleries and both directions. Expect less projection noise with more signs, possibly no improvement if viewpoint or geometry dominates. Float changes both projection and sign coding. No reserve access.

## Precision results

[Runner](physical_bits.py) and [panel counts](physical-bits.csv). Control score features on usable pairs and all control counts reproduced. Packed and decoded sizes verified.

| Representation | Bytes | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---:|---:|---:|---:|---:|---:|
| Full control |64|99|4|13175|752|6028|
| Wide |64|98|9|13213|973|6248|
| QR |64|99|11|13158|936|6842|
| QR wide |64|97|10|13201|935|6754|
| Float |6164|96|7|13267|884|6050|

The float arm added 92 hits (0.50 percentage points) and 132 unfamiliar accepts. It retained exact float32 neural coordinates after pooling, with auxiliary data still encoded. This comparison holds the image encoders and pooling fixed. It cannot bound other encoders or scoring functions. No additional sign arm met the unfamiliar budget on the first galleries.

## Follow-up on scoring

Two agents approved a development comparison using [regularized discriminant analysis](https://sci2s.ugr.es/keel/pdf/algorithm/articulo/friedman1989.pdf) on the existing comparison channels. Related [XQDA](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Liao_Person_Re-Identification_by_2015_CVPR_paper.html) learns a feature subspace. Here only the joint score distribution changes.

Reproduce the full 64-byte control. Standardize using balanced training weights only, substituting scale one for constant channels. Fit class means and population covariances with equal class priors using those weights. Compare equal pooling of the two within-class covariances (LDA), separate covariances (QDA), separate diagonals and a 50/50 mixture of pooled and class-specific covariances (RDA). Add 0.1 I once after mixing. Use Cholesky log likelihood ratios without clipping and assert finite scores. Refit the original gates per arm. Keep splits, directions and eligibility fixed. QDA may assign extreme mismatches high scores. Pooling may stabilize scarce genuine evidence, while diagonal scoring can double count cues.

### Scoring results

[Run physical_lda.py](physical_lda.py) with the same caches as physical_bits.py. [Per-panel and pooled results](physical-lda.csv). All scores were finite. Control counts reproduced. Each method used 64 bytes per enrolled object, excluding shared scoring parameters. The same 198 known opportunities were unavailable in each arm.

| Head | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | First rank /18480 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic |99|4|13175|752|6028|17818|
| LDA |95|6|12481|612|7282|17853|
| QDA |103|13|13503|1248|5544|17979|
| Diagonal |101|8|13158|1412|6072|17809|
| RDA |103|6|13155|837|6886|17960|

QDA ranked 97.29% correctly and accepted 73.07% correctly, with 1.26% unfamiliar accepts. This violates the open-set budget despite a low pair error rate. RDA gained 142 first ranks over logistic but lost 20 accepted hits. No scoring variant improved pooled hits over logistic while meeting both error budgets. These overlapping development trials give no evidence of independent success.
