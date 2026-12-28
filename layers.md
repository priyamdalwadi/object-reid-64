# Replacing DINO global features with foreground statistics

Two agents reviewed extraction and all seven scoring arms. [DINOv2](https://arxiv.org/abs/2304.07193) and [channel statistics](https://openaccess.thecvf.com/content/CVPR2021/papers/Nuriel_Permuted_AdaIN_Reducing_the_Bias_Towards_Global_Statistics_in_Image_CVPR_2021_paper.pdf) motivate a direct replacement. Earlier [patch work](words.md) used an auxiliary field. Here retain the 160 sign DINO allocation and [two separate 32-color codes](twins.md) with mean scoring, Gaussian 2026, ID30, two-way offsets, allowance 24 and half gap.

Compare original global CLS with foreground mean or population standard deviation for blocks 6, 9 and 12 separately. Apply final LayerNorm once to block output, omit CLS, unit normalize each patch. Use the same bilinear mask crop as the image for native, thin and wide training inputs. Keep patches at least half covered. Normalize each 768-vector. Fall back to the corresponding original CLS for empty support, fewer than two tokens for SD or norm below 1e-8. Preserve all invalid masks. Verify global cosine above 0.99999, support counts against the prior native cache, controls, fixed non-DINO bytes, both directions, large aspect changes and recurring errors. Thin masks may make texture statistics unstable. Replace all fitting, reference, calibration and evaluation paths consistently. Only the 420 development objects. No reserve.

## Development findings

Run [extraction](layers_extract.py) then [comparison](layers.py) from CameraLab. [Coverage](layers-coverage.csv) and [paired outcomes](layers.csv). The local RTX 2080 Ti processed 1680 views per aspect in about 9 seconds each, including resize and three layer summaries, excluding archive loading and model startup. Minimum global cosine versus cache was 0.99999976 on every aspect. Native foreground counts reproduced. Each arm fell back on seven native, six narrow and seven wide images, none valid for scoring. Original counts and unchanged non-DINO enrollment fields passed checks. No camera or edge measurement.

| Feature | First hits /132 | First unknown /708 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 | Wrong known | Recurring | Large change hits /2420 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLS |112|8|15445|907|9592|0|603|1276|
| 6 mean |111|9|15476|1245|11660|15|547|1330|
| 6 SD |108|11|15438|1887|12122|36|631|1360|
| 9 mean |110|9|15127|1032|11660|15|569|1129|
| 9 SD |113|17|15316|1781|12936|15|545|1306|
| 12 mean |111|8|15464|1158|11330|0|642|1307|
| 12 SD |109|8|14970|1087|9130|15|470|1177|

Every replacement failed the pooled unfamiliar limit of 991. Block 6 mean gained 31 net rolling hits but added 338 unfamiliar accepts. Block 12 SD lowered recurring errors by 133 while other unfamiliar errors rose from 304 to 617. It was the only replacement with fewer than 331 unfamiliar accepts in panel two (270), yet had 561 in panel zero. Keep global CLS. This tests complete replacement only. All trials reuse development objects.
