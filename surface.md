# Can a different 16-byte surface description separate similar products?

Two agents reviewed this retrospective study. [Ojala et al.](https://ieeexplore.ieee.org/abstract/document/1017623/) motivated local intensity comparisons. This is a custom count summary, without their uniform pattern coding or any claim of viewpoint invariance. Keep the [fixed smooth model protocol](fixed_transfer.md), 48 neural bytes, averaged opposing views, matching-row log differences and 15 comparison inputs. Refit each smooth verifier and both calibration gates from the same original roles. No external validation data.

Compare original bands with three whole-object profiles. Use the [distribution crop](distribution_extract.py), foreground eroded by a 5 by 5 square, and quantiles 0.125, 0.375, 0.625 and 0.875. First reproduce distribution with lightness, chroma magnitude, Laplacian and gradient. Next use lightness, each Lab chroma channel scaled by three around 128, and the same gradient (Sobel magnitude divided by four, then 48 times log1p). Finally replace only gradient with fractions times 254 for zero, one to two, three to five, and six to seven brighter neighbors, including eight in denominator. Use eight perimeter samples at offsets from {-2,0,2} squared excluding center, gray neighbor minus center strictly over three. These four rows compare corresponding bins without shifts. Round, clip to 0 through 254, add one to reserve zero. Abort on fewer than eight foreground pixels or invalid comparison. Check original band alignment, clipping, omitted bin and distribution parity.

Report actual gate results and separate [hindsight bounds](gate_limit.md) on all ten existing panels. Verify baseline parity. Texture may depend on resolution, global statistics lose spatial cues and chroma scaling may clip. No tuning on the extra groups.

## Results

[Calibrated outcomes and separate hindsight limits](surface.csv), [profile checks](surface-check.csv). Before scoring, the distribution parity check caught a transposed quantile matrix. Removing the transpose restored the prescribed row order. All 4476 original band profiles matched the cache, as did all 1548 extra distribution profiles. Control gates, counts and bounds reproduced. No fallback or invalid comparisons. Amplified chroma clipped 482 of 35808 channel values, including 281/3872 in pillows. Distribution clipped 17/71616. Mean omitted eight-neighbor fractions ranged from 1.03% for fixtures to 3.19% for pillows.

| Profile | Original hits /11088 | Original unfamiliar /10080 | Original false pairs /454608 | Extra hits /17028 | Extra unfamiliar /62858 | Extra false pairs /1740464 |
|---|---:|---:|---:|---:|---:|---:|
| Bands |9218|13|1452|9593|596|8514|
| Distribution |9108|0|902|9726|787|7502|
| Color and gradient |10000|26|1144|10475|1141|9900|
| Color and neighbor counts |9593|4|902|10048|1194|11638|

Color and gradient improved original and transfer acceptance but almost doubled transfer unfamiliar errors. On extra first galleries, 117/176 hits came with 16/598 unfamiliar accepts versus 114 hits and five accepts for bands. On rolling pillows, color and gradient improved hits from 1118 to 1540 but increased unfamiliar accepts from 73 to 576. Its hindsight ceiling under both constraints actually dropped from 1708 to 1434. No replacement enabled a feasible hindsight pass on any of the four extra categories. Keep the band baseline for now. These are correlated development observations.
