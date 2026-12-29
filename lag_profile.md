# Four distances for surface texture

Two reviewers approved a development study. [Texture classification using spatial differences](https://acrs-aars.org/proceeding/ACRS2005/Papers/HRP3-2.pdf) motivates testing whether vertical changes at widely spaced scales help when horizontal patterns are foreshortened. Test the combined encoding and comparison, without claiming invariance.

Replay [original and relative controls](band_grad.md). For each foreground crop use vertical pairs at 1, 4, 16 and 64 canonical pixels. Both endpoints must be in the eroded mask, gaps between allowed. Compute mean absolute gray difference divided per pair by max(20, mean endpoint intensity), or divide by max(10, foreground gray standard deviation) for the contrast arm. Multiply respectively by 254 or 100, round nearest even, clip to 0..254 and add one. Zero if fewer than eight pairs. Average opposing valid codes per lag, nearest even. Replace only bytes 51,55,59,63 (zero based), check every other byte. For matching, average log(1+absolute difference) over overlapping lags and take order statistics at nearest-even indices 0.5 and 0.75 times (count minus one). If none overlap use log(17) in all three positions as a fixed intermediate penalty. Keep color coverage unchanged.

Use identical smooth fitting, calibration, evaluation and 64-byte budget as band_grad. Verify control counts. Report missingness and clipping by category, angle and aspect, plus first and cyclic outcomes at +/-90 degrees including eligibility, unfamiliar accepts, false pairs and pillow gains/losses. Thin objects may lack long distances, varying crops change scale, and folds or gaps can dominate texture. Reuse only previously examined development products. Require 85% accepted correct and under 1% each error.

## Results

Run [lag_profile.py](lag_profile.py) from CameraLab after band_grad. Both controls reproduced, including both calibration thresholds. The 60 other bytes matched in all arms. [Support](lag-support.csv) counts the 6024 source views once each. Only distance 64 missed support (63 images), with 26 local and 16 contrast clips at that distance. No zero-overlap comparisons. [All outcomes](lag-profile.csv) count repeated, dependent galleries.

| Arm | Original correct /11088 | Extra eligible /68112 | Extra correct /68112 | Extra unfamiliar /251432 | Extra false pairs /6961856 |
|---|---:|---:|---:|---:|---:|
| Original |9218|54343|41023|2102|40106|
| Relative |9533|56743|45342|4178|48686|
| Local intensity |9664|59491|44781|3132|69388|
| Contrast |9420|59421|43871|3146|71522|

Local intensity leaves more than the required 57896 correct winners above the pair threshold. This only establishes eligibility. It accepts 14710 fewer correct winners after confidence filtering and still exceeds the unfamiliar budget by 618. It also fails first extra galleries with 493/704 correct, 55/2392 unfamiliar and 657/67408 false pairs. Original rolling errors were 2/10080 and 1188/454608. Contrast violates both extra error limits.

Local intensity gains 1378 pillow hits and loses 389 for 5154/21296. Its pillow false pairs rise from 12870 to 29194 of 2555520. Planters and stools account for 2159 of 3132 unfamiliar accepts. These opposing effects make the pooled pair rate misleading. No replacement or independent validation justified.
