# Conditional confidence after a raw match floor

Two reviewers approved this development study. [Cascade classifiers](https://courses.cs.washington.edu/courses/cse591f/04au/viola-papers/CRL-2001-1.pdf) motivate testing the second stage on survivors. Unlike [independent gates](exact_gallery.md), only unique winners passing the first gate determine the confidence tail. Count all unfamiliar probes in the denominator. The [retrospective diagnostic](vertical.md) motivated the direction only. Do not use its thresholds.

Replay Gaussian 2026 and Eigen 16 with twin original and pooled uniform palettes under the prior 24/6116 and half-gap gates. Keep these four 64-byte pipelines fixed. For each test inclusive raw pair allowances of 3, 4, 6, 12 and 24 per 6116. Set floor just above the next nonmate score. Use first calibration gallery and exact uniform subsets (all nonself pairs for the latter). Require two valid candidates and reject tied winners. Among eligible unfamiliar winners set top plus half-gap cutoff just above the first over-budget group with inclusive 2/236 overall or strict below 1% overall. The first gallery has identical integer allowances so run it once. If already within budget impose no confidence veto. Use integer multiplicities for exact subsets.

Verify control counts, pair monotonicity, small exhaustive cases including ties and invalids, and report every arm, both directions, raw and conditional coverage, both errors and paired changes. Prediction: a stricter raw check may make the second veto redundant, increasing accepted hits but risking false matches on another panel. Very few high-scoring pairs control the cutoffs. No reserve use, threshold transfer guarantee or independent claims.

## Results

Run [conditional.py](conditional.py) from CameraLab with the vertical caches. [All 384 panel rows](conditional.csv) include rates, directions, thresholds, raw losses, paired changes and veto counts. All four controls reproduced. Exact integer mass and conditional cuts matched small exhaustive cases including invalids and ties. Pair counts were monotone. The confidence veto became redundant on only one panel each for the Gaussian first-gallery arms at allowance 3.

Rolling hits out of 18480 in ascending allowance order (3, 4, 6, 12, 24). First uses the initial calibration gallery. Exact-two and exact-strict use uniform subsets at 2/236 inclusive and below 1% respectively. Each original control had the same hit count as its first 24 arm.

| Neural | Palette | First | Exact-two | Exact-strict |
|---|---|---|---|---|
| Gaussian | Original |15058 15074 15314 15414 15445|13974 13912 13888 13832 13832|14341 14255 14169 14079 14079|
| Gaussian | Uniform |15110 15172 15338 15456 15473|13956 13854 13763 13715 13715|14319 14212 14126 14120 14120|
| Eigen | Original |14948 15070 15075 15259 15266|14146 14141 14032 14011 14011|14454 14363 14300 14316 14316|
| Eigen | Uniform |15032 15104 15182 15380 15402|14112 14132 14080 14024 14024|14410 14417 14370 14271 14271|

All 60 alternatives missed both 113 first and 15708 rolling hits. None improved rolling recognition over its own control. All pooled rolling unfamiliar counts were at most 941/99120 and false pairs at most 12672/2568720. The Gaussian uniform first 24 arm had 440/33040 unfamiliar accepts on its worst panel and 15 wrong known accepts overall.

Eigen uniform first 4 cut false pairs from 11946 to 1628 and unfamiliar accepts from 742 to 578 but lost 298 correct accepts. On panel 1 it accepted only 4367/6160 genuine and 26/33040 unfamiliar, while panel 2 accepted 5102 and 305. The confidence cutoff for panel 1 rose from 3.998 at allowance 3 to 4.224 at allowance 4. Conditioning on survivors alone did not solve the imbalance between panels. No independent validation or new default.
