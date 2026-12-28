# Six bytes for spatial texture

Two reviewers approved this development comparison. [Local binary patterns](https://ieeexplore.ieee.org/abstract/document/1017623/) and [color correlograms](https://www.cs.cornell.edu/~rdz/Papers/Huang-CVPR97.pdf) motivate two inexpensive adaptations. The [projected N2P0](nuisance.md) comparison does not need the six spread bytes at offsets 58-63 because its subtraction multiplier is zero. Retain all preceding 58 bytes including both neural reliability codes. Compare padding, six 8-bit pattern frequencies, six 8-bit color similarities, and both in shared bytes (pattern high nibble). Include separate 4-bit arms with zeroed spare nibbles to measure rounding damage.

Use the canonical 448 RGB canvas, minimum channel below 235 and 5x5 erosion. For grayscale, use the eight immediate neighbors clockwise from top left. Set a bit when neighbor >= center. Require all nine pixels foreground. Up to two circular bit transitions maps to min(ones,8-ones), otherwise bin five. For horizontal and vertical pixel offsets 1,4,16 compute fractions with Euclidean Lab difference <=3 and <=12. OpenCV uint8 Lab with lightness rescaled to 0..100. Require both endpoints foreground. Average supported directions equally. Require eight samples per direction or pattern histogram. Ignore missing directions and missing enrollment views. No support gives missing code zero. Average available front/back frequencies then encode 1 + round(frequency times 254 or 14). No quantization for the query.

Compare normalized decoded patterns via Hellinger and color via one mean absolute difference per threshold over supported offsets. Use zero for unavailable comparison. Log missing support and quantization. Test every previous panel, the same nested hue.py logistic and gates on original galleries, report original and all correlated shifts. Require 64-byte round trip, padded control parity and no tuning by category. Printed surfaces may be distinctive. Matte edges, side-only fabric and small patterns may make these cues unreliable. No new holdout access.

[Extraction](texture_extract.py), [comparison](spatial_texture.py), [summary](texture-summary.csv), [shifts](texture-shifts.csv), [quantization audit](texture-audit.csv). Run the scripts in order from CameraLab after the projected baseline. All 4188 images supported every measurement. Control counts matched, all arms preserved the original eight comparison features exactly, and both packed nibbles matched their separate controls.

| Added cues | First correct /440 | First unfamiliar /827 | Correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Pillow correct /5324 |
|---|---:|---:|---:|---:|---:|---:|
| None |351|10|35055|754|8029|1486|
| Pattern 8 |347|9|34476|690|7663|1487|
| Neighbor 8 |348|10|34799|792|7781|1550|
| Pattern 4 |345|8|34171|691|7988|1424|
| Neighbor 4 |350|9|34771|773|7793|1531|
| Both 4 |341|8|33807|728|7907|1485|

Summing distinct texture codes within panels gave 1046 of 1047 for eight-bit patterns and 402 for four-bit, with mean absolute frequency errors 0.00098 and 0.01828. For color neighbors these counts were 1047 and 787 with errors 0.00098 and 0.01710. These counts describe the extra bytes alone. Neither eight-bit cue improved pooled recognition. Keep the padded control.

## Studio geometry diagnostic

Two reviewers approved this study. Prior [ALOI geometry](turn.md) was insufficient. [ABO](abo.md) catalog spins may carry studio framing cues. Test them separately from appearance. Use original foreground threshold minimum below 235, morphological closing and component filtering from quarter_extract.py. Resize the whole image to longest side 640 before masking for efficiency. Keep frame aspect ratio. Use full frame if below 1.5% foreground, report fallbacks. Measure 1st and 99th foreground pixel row percentiles relative to image height (pixel centers). Split foreground bounding box height into four bands in order using array_split. Store foreground fraction of each full band within box width. Mean opposing view values then round times 255. Preserve first 58 bytes. Compare padding, two row bytes for height only, same bytes for height and center, four occupancy bytes alone, and all six. Zero unused slots. Use log1p of 255 times absolute height or center difference derived after decoding, and log1p of 255 times mean absolute occupancy difference.

Same projected N2P0 folds and thresholds refit on clean inputs only. Report original and all overlapping shifts. With weights and thresholds fixed, separately scale probe row extent by 0.9 and 1.1 around its midpoint, and shift both endpoints by plus or minus 0.05 frame height. Clip to [0,1] and count clipped probes. Keep band fractions unchanged by construction. This tests sensitivity of geometry channels only. It cannot demonstrate physical camera robustness or metric size. No independent validation.

[Extraction](studio_extract.py), [scoring](studio_geometry.py), [panel and sensitivity summary](studio-summary.csv), [clean shifts](studio-shifts.csv), [coverage](studio-audit.csv). Run the two scripts in order from CameraLab with the preceding caches. All 4188 masks avoided fallback. Padded counts matched and all 64-byte records round-tripped.

| Geometry | First correct /440 | First unfamiliar /827 | Clean correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Passing shifts /1047 |
|---|---:|---:|---:|---:|---:|---:|
| None |351|10|35055|754|8029|266|
| Height |351|9|34902|782|7756|236|
| Height and center |347|9|34656|780|7808|238|
| Shape |352|9|35223|725|7649|246|
| Combined |353|10|35044|790|7937|195|

Shape added 168 correct trials while preventing 29 unfamiliar and 380 pair errors, but 20 fewer individual shifts passed all targets. The four shape bytes give 62 active bytes plus two padding bytes. Recognition was only 25.60% on pillows and stools accepted 4.05% of unfamiliar queries. Pooled results hide substantial heterogeneity. Original shape trials missed both 374 correct and at most eight unfamiliar accepts. No independent test used.

Probe endpoint clipping occurred in 0, 1195, 1262 and 670 of 2094 probes respectively for smaller, larger, up and down. This explains why even height can change with translation. Shape and padded features remained identical in all four perturbations. Combined changes in correct trials were +548, +784, -927 and -1001. Corresponding unfamiliar changes were +68, +56, -61 and -104. This synthetic feature sensitivity check cannot predict performance on real camera motion.
