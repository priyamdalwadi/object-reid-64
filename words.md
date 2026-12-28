# A local visual vocabulary in twelve bytes

Two reviewers approved this physical development study. [Video Google](https://www.robots.ox.ac.uk/~vgg/publications/2006/Sivic06c/sivic06c.pdf) and [AnyLoc](https://github.com/AnyLoc/AnyLoc) motivate encoding recurring parts. Unlike our [patch pooling](limits.md) test, preserve a histogram of local appearances. No location or test frequency information.

Repeat [angle fit full](angle_fit.md), including original setup, 128 fitting IDs, separate calibration, both single quarter turns and all shifts. Reuse the 12 empty bytes at offsets 44 through 55. Compare blocks 6, 9 and 12 of the same DINOv2 Base model separately, after final layer norm and L2 normalization, omitting CLS. Transform the binary mask like the native 224 crop with linear interpolation in float. Keep patches with at least half coverage. Exclude unusable frames from codebook fitting. Keep missing trials and use zero similarity if unsupported.

Fit independent spherical k-means vocabularies of 24 or 96 centers on fitting images only. Sample 32 tokens per supported valid view, replacing only if needed. Reset NumPy seed 2026 per vocabulary. One random sample initialization, 20 cosine assignment and normalized mean updates, retaining empty centers. Use all supported tokens for encoding. Average per-view frequencies over available opposing enrollment views. For 24 words round 15 times square root frequency into 4 bits. For 96 encode presence in either view. Compare decoded vectors by cosine to continuous square root query frequencies. Append one channel to the same balanced scorer and recalibrate as before. Record coverage, occupancy, saturation, codebook size and timing. Mid-level tokens could preserve texture but presence could saturate. Vocabulary and coding change together. No independent access.

## Results

Run [words_extract.py](words_extract.py) and [words.py](words.py) from CameraLab after the native study. [Counts](words.csv) and [coverage and costs](words-cost.csv). Control counts reproduced. The minimum global descriptor cosine against the original cache was 0.99999976. The three layers shared 180388 supported patch locations, with seven empty views and three unusable enrollment records. All 198 unavailable known trials remained in the denominator.

| Block and words | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---:|---:|---:|---:|---:|
| Control |99|4|13175|752|6028|
| 6 / 24 |100|4|13066|768|6358|
| 6 / 96 |100|4|13118|810|6116|
| 9 / 24 |100|4|13077|775|6314|
| 9 / 96 |98|4|12916|759|6402|
| 12 / 24 |97|9|13032|813|5874|
| 12 / 96 |97|6|12978|830|6314|

Every variant lost hits and increased unfamiliar accepts across shifts. The 96-bit records used 50.0%, 51.3% and 16.7% of bits respectively including invalids. None filled all 96 bits. Only block 12 had maximal four-bit values (11 bins). Shared float32 centers cost 73728 or 294912 bytes. PC forward pass and token collection took 8.93 seconds across 1680 frames. Fitting and assigning a vocabulary took 0.49 to 1.23 seconds per fold on cached tokens. These are single batch observations excluding input preparation.

## Follow-up on patch interactions

Two reviewers approved the full control and six comparisons using the same cached patches and folds. Inspired by [compact bilinear pooling](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Gao_Compact_Bilinear_Pooling_CVPR_2016_paper.html), draw two successive 768 by 96 Gaussian float32 matrices A and B with NumPy default seed 2026 shared across layers and folds. At each block compare mean(XA) with mean((XA) times (XB)), multiplying elementwise before averaging. Subtract the supported setup role mean in each projected space. Unit normalize each view. Empty or zero queries give zero. Average opposing enrollment vectors and pack 96 signs with zero positive. Retain baseline invalid handling. Assert nondegenerate eligible enrollment vectors. Use continuous query cosine to decoded signs, one extra feature. Refit identically. Record balance, duplicate codes and ties. Interactions might retain texture but 96 products could be noisy.
