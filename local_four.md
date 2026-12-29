# Local texture and proportions inside 64 bytes

[Ojala et al.](https://ieeexplore.ieee.org/abstract/document/1017623/) introduced rotation invariant uniform local binary patterns. Our coarse square-grid variant addresses in-plane texture only. It cannot undo occlusion. Two reviewers approved the [cyclic](probe_gallery.md) development study. They expect width to help structured shapes but to change with viewpoint.

Compare cyclic, padded 160 DINO bits, then fill bytes 20..23 with texture (primary), width or mixed. Keep the shared centroid calculation and renormalize the first 160 query coordinates. For texture compare eight immediate neighbors >= center in clockwise order on fully foreground 3x3 windows of the eroded crop. Count fractions with <=2 circular transitions and 0 or 8, 1 or 7, 2 or 6, or 3 through 5 ones. Remaining mass is nonuniform. Missing below eight windows. Width uses mean outer foreground span per row divided by crop width in four equal-height bands. Empty rows count zero. Mixed uses first two texture bins plus top and bottom widths. Encode fractions as 1 + nearest even rounded 254 times value. Zero means missing. Average valid enrollment codes and round. Use four log1p absolute differences with log(17) for missing.

Refit both smooth heads, cyclic corrections and calibration independently with unchanged roles and thresholds procedure. Check prefix, reversal, packing, missingness, paired effects by thinness and nonuniform fraction >= .1. Four starts, 387 development IDs, 22 per gallery, +/-90, >=85% correct and <1% both errors. Dependent shifts and no fresh validation.

## Results

From CameraLab run local_four_extract.py then local_four.py. [Decisions](local-four.csv), [gate audit](local-four-audit.csv), [paired outcomes](local-four-paired.csv). No missing or saturated codes in 6024 hash-verified crops. 5856 had nonuniform fraction >= .1 (rough=1). Control reproduced. First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar by fold|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|58224|877 + 750|6666|46|55455|
|Pad|1215 / 20|58565|930 + 769|6710|46|55388|
|Texture|1176 / 21|56418|735 + 669|2860|122|55254|
|Width|1166 / 21|56051|655 + 810|4224|58|55248|
|Mixed|1177 / 19|56471|683 + 674|2728|68|55771|

No pass. Texture lost 2147 hits vs pad and removed 295 unfamiliar accepts net. Mixed ranked the true item first 67172 times versus 67104 for cyclic but accepted 1753 fewer correct matches. It prevented 616 unfamiliar accepts while adding 346. Pillows accounted for the entire net benefit (946 to 577) while each other category worsened. Thin-view errors dropped from 80 to 41 but hits dropped by 461. Only 4052 absent searches came from the lower nonuniformity group. Repeated shifts are dependent. Even fitting both gates on evaluation labels within each fold fell short of the target. Preserve cyclic as reference.
