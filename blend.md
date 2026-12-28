# Blending global and local scores on one record

Both agents approved 20 paired development settings. Following [score fusion](https://cse.msu.edu/~rossarun/pubs/RossScoreNormalization_PR05.pdf) compare the [short global and local](dual.md) scores without adding another enrolled record. Freeze DINO 128 global + 32 block 12 mean signs, SigLIP 96 signs, two 32-color enumerated palettes. Use Gaussian seeds 2026 through 2029 for every neural branch including the local suffix.

Refit ID30 once with all columns and once dropping local column 11 from every path. Keep palette column 12. Reproduce both prior endpoints for 2026. Verify same eligibility, ignored suffix and byte count. Compute setup and query offsets per model, then weight the full adjusted pair logit by 0, 0.25, 0.5, 0.75 or 1 and the shorter one by the complement. Mask invalid comparisons. Rank and fit separate first-gallery pair (24) and independent half-gap gates. Report paired changes, per-seed errors, score scales, shared overhead and calibration drift. Different scales could skew nominal weights. Do not choose a winning seed or weight or use reserve objects.

## Results

[Run blend.py](blend.py) after the dual study. [Gates and paired counts by panel](blend.csv), [costs and scales](blend-cost.csv). The original endpoints reproduced. The stored suffix supplied the local channel and reversing all its bits negated its score without changing the short scorer output. Both models used one 64-byte enrollment. All seeds used matched local and global random streams. Means below repeat the same objects across seeds and shifts.

| Full weight | Hits 2026 | Hits 2027 | Hits 2028 | Hits 2029 | Mean recognition | Unknown | False pairs | Panel-seed unknown failures /12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0|15589|14849|15299|14880|82.00%|0.814%|0.425%|5|
|0.25|15589|14899|15420|15006|82.41%|0.827%|0.411%|6|
|0.50|15484|14817|15420|15000|82.14%|0.786%|0.432%|6|
|0.75|15280|14764|15411|14869|81.61%|0.784%|0.420%|6|
|1|15163|14687|15385|14884|81.33%|0.759%|0.403%|4|

None reached 15708 rolling hits. At 0.25, recognition increased by 0.40 percentage points on average versus short alone. Unfamiliar counts were 964, 696, 1013 and 607 of 99120, with panel two exceeding its budget every time. Pair floor changes relative to short ranged from -0.023 to +0.121 and confidence cutoff changes from -0.095 to +0.145. At 0.5 or above at least one panel also exceeded its pair budget. All weights through 0.5 had 15 wrong known accepts each across seeds, with none at higher weights.

The ratio of full to short calibration logit SD ranged from 1.020 to 1.087. Mean PC batch times for both calibration and evaluation matrices including reference adjustments were 96 ms short and 91 ms full, excluding extraction, fitting and thresholding. Intermediate weights use both heads (about 187 ms combined in this implementation), sharing reference banks and adding a 12-coefficient linear head with intercept (104 bytes float64). No additional persistent enrollment. No independent validation or new default.
