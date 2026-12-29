# Shape detail in twelve bits

Local review of the four highest GP16 error counts per panel (first CSV occurrence on ties, skip reverse duplicates) showed repeated confusions involving brown mushrooms and a pastry, two red toys with very different silhouettes, cylindrical products, nesting dolls and printed mugs. The [ordered error list](gate-transfer-pairs.csv) motivates testing [region properties](https://www.mathworks.com/help/images/ref/regionprops.html) and coarse width profiles after [earlier area features](change.md). Both reviewers approved this development experiment.

Reproduce PP16 and GP16 majority controls with native gates. Repack the twelve 1..255 outer appearance values at offsets 32..43 using nearest-even (x-1)/2, decode as 1+2q. Invalid records stay zero. Append three 4-bit digits within these same twelve bytes. Test zero padding and three options. Use the same majority mask and raw fallback as vertical bounds. Count occupied pixels per row including internal zero rows. Split bounding height by pixel-center thirds, assign exact boundaries to later bands and use zero for empty thirds.

1. Three band means divided by maximum row count.
2. Box fill, solidity (pixel count divided by rasterized convex hull count), log1p bounding width divided by log(193).
3. Three log1p band mean counts divided by log(193).

Average per-view values before nearest-even rounding times 15. Compare decoded digits with continuous query values times 15 using three log1p absolute differences. Neutral inputs in padded arm. Standardize in head, leaving existing scales unchanged. Keep two-way supports, ID30, 24 and half gap first gates. Refit all paths. Check original counts, round trips, range, endpoint occupancy, empty thirds, both directions, paired changes, flagged ordered pairs and all errors. Flagged means previously accepted by GP16 in that direction. Report extra processing time separately. View changes may erase any width gain and absolute widths depend on the rig. No independent images or relabeling.
