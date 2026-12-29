# Shape detail in twelve bits

Local review of the four highest GP16 error counts per panel (first CSV occurrence on ties, skip reverse duplicates) showed repeated confusions involving brown mushrooms and a pastry, two red toys with very different silhouettes, cylindrical products, nesting dolls and printed mugs. The [ordered error list](gate-transfer-pairs.csv) motivates testing [region properties](https://www.mathworks.com/help/images/ref/regionprops.html) and coarse width profiles after [earlier area features](change.md). Both reviewers approved this development experiment.

Reproduce PP16 and GP16 majority controls with native gates. Repack the twelve 1..255 outer appearance values at offsets 32..43 using nearest-even (x-1)/2, decode as 1+2q. Invalid records stay zero. Append three 4-bit digits within these same twelve bytes. Test zero padding and three options. Use the same majority mask and raw fallback as vertical bounds. Count occupied pixels per row including internal zero rows. Split bounding height by pixel-center thirds, assign exact boundaries to later bands and use zero for empty thirds.

1. Three band means divided by maximum row count.
2. Box fill, solidity (pixel count divided by rasterized convex hull count), log1p bounding width divided by log(193).
3. Three log1p band mean counts divided by log(193).

Average per-view values before nearest-even rounding times 15. Compare decoded digits with continuous query values times 15 using three log1p absolute differences. Neutral inputs in padded arm. Standardize in head, leaving existing scales unchanged. Keep two-way supports, ID30, 24 and half gap first gates. Refit all paths. Check original counts, round trips, range, endpoint occupancy, empty thirds, both directions, paired changes, flagged ordered pairs and all errors. Flagged means previously accepted by GP16 in that direction. Report extra processing time separately. View changes may erase any width gain and absolute widths depend on the rig. No independent images or relabeling.

## Results

Run [breadth.py](breadth.py) from CameraLab after mixed codec. [Packing](breadth_codec.py), [results by panel](breadth.csv), [mask and digit audit](breadth-quality.csv). Both native controls reproduced. The 96-bit block and 64-byte assertions passed. The reconstructed appearance values were within one byte level. The three padded features were zero. Of 1673 valid views none had empty thirds. The three alternatives had respectively 1, 0, 0 zero digits and 153, 131, 10 maximum digits among 1251 codes from 417 enrollments. No clipping. Computing all three descriptors together took about 360 microseconds per valid view on this PC, excluding mask filtering, packing and scoring.

| Code | Shape | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Flagged | Other |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PP16 | Native |113|6|15636|884|9284|827|57|
| PP16 | Padding |112|7|15541|848|9130|821|27|
| PP16 | Relative |113|6|15536|879|9614|830|49|
| PP16 | Region |113|10|15572|1022|9724|981|41|
| PP16 | Absolute |113|9|15515|1030|9174|994|36|
| GP16 | Native |113|13|15815|1067|10494|1067|0|
| GP16 | Padding |111|14|15660|1063|10516|1060|3|
| GP16 | Relative |112|12|15657|1035|10516|979|56|
| GP16 | Region |111|14|15729|1354|10032|1158|196|
| GP16 | Absolute |113|15|15754|1338|9680|1187|151|

Relative GP16 eliminated the 15 wrong known accepts and reduced previously flagged unfamiliar errors by 88, but had 56 other unfamiliar errors and 158 fewer correct accepts than native. Absolute GP16 recovered 94 of the 155 hits lost from precision reduction, at a net cost of 275 more unfamiliar accepts versus padding. No geometry option recovered all lost hits, and none passed the rolling targets. The flagged rows are selected from earlier failures and shifts repeat identities. No change to default.
