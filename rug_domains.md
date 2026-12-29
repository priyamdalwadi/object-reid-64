# Do calibrated rug decisions transfer beyond flat products?

[Category-agnostic re-identification](https://www.sciencedirect.com/science/article/pii/S0031320326008149) motivates checking generalization. Here every gallery is within a category. Both reviewers approved before extraction. Reuse the frozen box and quad models including gates from [the rug test](rug_blind.md) with encoder and model digest checks and calibration parity. No new blind images or tuning. Expect poorer geometric alignment for nonplanar objects.

Repeat [blend_domains](blend_domains.md) masks, order, source checks and counts. Only 22 chair spins have nominal quarter turns and no absent probes. Preserve unmeasured views on 60 sneaker listings and 300 known and 300 unfamiliar nighttime vehicles, single enrollment duplicated for vehicles, no padded queries counted. Separately use all 387 [category_drop](category_drop.md) development products, same hash-sorted halves, four starts, opposing enrollment, +/-90 single probes. Check image hashes, gallery order, denominator parity, ties rejected, extraction time, quadrilateral and full-frame fallbacks, paired hits and errors and distinct unfamiliar offenders per domain. Same 64-byte records, first and rolling >=85% correct acceptance and both error rates below 1% where measurable. Descriptive transfer only.

## Results

Run rug_domain_extract.py then rug_domains.py from CameraLab. Calibration and image checks passed. [Fallbacks and timing](rug-plane-extract-chair.csv), [counts](rug-domains.csv), [per-block detail](rug-domains-detail.csv). Start denotes sneaker probe pass or vehicle block offset for those two domains. The comparison is paired quad versus box. Block denominators, gains and losses reconciled. No tied winners. Both methods used 64 bytes per enrolled record.

Domain | Box correct | Box unfamiliar | Box false pairs | Quad correct | Quad unfamiliar | Quad false pairs
---|---:|---:|---:|---:|---:|---:
Chairs | 24/44 | unavailable | 672/924 | 11/44 | unavailable | 855/924
Sneakers rolling | 876/3960 | 2671/6840 | 12034/233640 | 750/3960 | 5919/6840 | 72952/233640
Vehicles | 10/300 | 62/300 | 195/12900 | 35/300 | 254/300 | 2186/12900
Four types first | 941/1408 | 448/1688 | 1969/66704 | 921/1408 | 979/1688 | 11213/66704
Four types rolling | 43666/68112 | 25293/91672 | 97086/3447136 | 42052/68112 | 51484/91672 | 541552/3447136

The nominal chair rotations resulted in 20 and 33 accepted wrong IDs. The planar representation failed well before threshold selection. It ranked only 58475 and 50483 true products first out of 68112, compared with 66254 for the earlier [category exclusions](category_drop.md). Quad fell back to box on 72/88 chair and 231/300 sneaker photos. Zero fallbacks on vehicles does not imply correct localization since the image border can fit a rectangle. One chair family overlapped the older 1167-product study. This is transfer on reused data and supplies no physical-angle evidence for shoes or vehicles.
