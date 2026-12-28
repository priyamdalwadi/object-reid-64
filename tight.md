# Tight frames in the learned feature span

Two reviewers approved this development comparison. [Optimal tight frames](https://arxiv.org/abs/quant-ph/0106070) motivate a different projection from [ambient QR](physical_bits.md). Freeze [two eight-byte palettes](twins.md) at enum32-mean and the original ID30 two-way gates (24, half gap). Pair Gaussian and tight projections at seeds 2026 through 2029. No best seed selection or reserve access.

Use original full Gaussian shapes before truncating to 160 and 96 columns. Extract an orthonormal basis U from each fitting-only symmetric discriminant map separately for each fold. Assert exactly 64 eigenvalues above one millionth of the largest and no substantial negative eigenvalue. For prefix P take the thin polar factor Q of U transpose times P. Replace P with sqrt(width) U Q. Verify tightness after float32 conversion and original 2026 counts. Keep enrollment signs, continuous queries, compensation, support paths and 64-byte fields identical in procedure. Refit heads and thresholds.

Audit complete development identities after fixing projections. Compare cosine to continuous and signed projections before compensation, separately on mates and nonmates. Measure residual outside the span, saturation, rank changes, ties, errors and first versus overlapping galleries. Preserving continuous cosine may not help after thresholding signs.

## Results

[Runner](tight.py), [paired outcomes](tight.csv), [cosine audit](tight-coverage.csv). Run from CameraLab after twins. The 2026 baseline reproduced. Every rank and frame assertion passed. Maximum off-span residual norm on complete cases was 3.23e-7. Equal-weight means across seeds, panels and branches follow. Cosine errors are absolute deviations from the full mapped cosine before reliability correction.

| Projection | Continuous mate | Continuous nonmate | Signed mate | Signed nonmate |
|---|---:|---:|---:|---:|
| Gaussian |0.02290|0.06556|0.16516|0.08055|
| Tight |2.70e-8|7.39e-9|0.16387|0.06052|

No audited signed cosine reached absolute 0.99. Tight projection removed nearly all continuous error. Binary enrollment still caused substantial mate error.

| Seed | Projection | First hits /132 | First unknown /708 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 | First rank /18480 |
|---|---|---:|---:|---:|---:|---:|---:|
|2026|Gaussian|112|8|15445|907|9592|18113|
|2026|Tight|107|5|15161|754|10494|18181|
|2027|Gaussian|105|5|14757|665|11110|18089|
|2027|Tight|108|6|15215|708|12848|18116|
|2028|Gaussian|113|10|15529|1035|11748|18115|
|2028|Tight|114|6|15364|848|12034|18165|
|2029|Gaussian|107|5|15088|622|10010|18091|
|2029|Tight|106|5|14869|616|11242|18149|

Tight projection changed 112 known winners per seed on average, gaining 50.75 correct ranks but losing 52.5 correct accepts. It reduced average unfamiliar accepts by 75.75 and increased false pairs by 1039.5. No valid top ties. Wrong accepted known matches totaled 36 for Gaussian and zero for tight across the four runs. The 2028 tight first gallery aggregate passed all three thresholds but its rolling results missed 344 hits and panel two had 432 unfamiliar accepts versus 330 permitted. No rolling arm reached 85%. Retain the original baseline. Seeds repeat development trials and cannot substitute for independent validation.
