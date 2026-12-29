# Vertical bounds from two bytes

Two reviewers approved this development comparison. [ALOI](https://aloi.science.uva.nl/aloi/technical_details.html) has a controlled camera setup. Following [our geometry studies](change.md), test whether vertical silhouette endpoints are useful across quarter turns. The existing two frame-relative row bytes are setup specific. No assumption of invariance to camera movement, scale, or segmentation error.

Freeze [twins](twins.md) enum32 mean, Gaussian 2026 and Eigen 16, 64 bytes, all training and reference roles, two-way corrections, ID30 and first calibration gates (24, half gap). Use original non-eroded foreground rows repeated by pixel mass and linear percentile interpolation at p and 100-p for p in 1 (baseline), 0, 0.25, 2 and 5. Add half a pixel, divide by 144, empty mask maps to zeros. Average opposing bounds before nearest-even rounding times 255. Compare continuous query bounds with decoded bytes. Keep height and midpoint, with or without two extra features log1p absolute upper and lower differences in byte units. Use the standard head scaler, leave existing nine robust scales untouched. Recompute both support paths and fit every head and gate.

Check parity, endpoint order, clipping, invalids, per-panel paired changes, directions, both errors and first and rolling counts. Audit how far extremes move relative to trimmed rows and the effect of a single additional pixel at the top on bounds only. Extremes may retain thin parts but amplify mask noise. Additional distances may simply change regularization. No reserve or new images.

## Results

Run [row_bounds.py](row_bounds.py) from CameraLab after pyramid. [Panel and paired counts](row-bounds.csv), [bound sensitivity](row-bounds-quality.csv). Original byte coordinates and both control outcomes reproduced. Bounds were ordered and within range. All 1673 usable views had positive span. Six masks were empty. No valid record failed the byte check. The added distances use two additional head coefficients.

| Encoder | Trim per end (%) | Add ends | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Wrong known |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Gaussian|1|no|112|8|15445|907|9592|0 |
| Gaussian|1|yes|114|12|15637|1228|9196|15 |
| Gaussian|0|no|113|6|15315|775|9196|15 |
| Gaussian|0|yes|115|14|15737|1385|9526|29 |
| Gaussian|0.25|no|113|7|15521|886|10010|15 |
| Gaussian|0.25|yes|113|16|15793|1480|9922|29 |
| Gaussian|2|no|111|8|15240|839|10032|0 |
| Gaussian|2|yes|113|11|15587|1066|9174|0 |
| Gaussian|5|no|110|8|15107|1041|10494|16 |
| Gaussian|5|yes|111|9|15427|1078|9372|16 |
| Eigen|1|no|109|6|15266|672|12672|0 |
| Eigen|1|yes|111|7|15306|667|11858|0 |
| Eigen|0|no|111|5|15367|677|11330|15 |
| Eigen|0|yes|113|6|15588|893|9086|15 |
| Eigen|0.25|no|112|6|15412|699|12364|0 |
| Eigen|0.25|yes|111|6|15381|671|11902|0 |
| Eigen|2|no|110|6|15301|701|12298|0 |
| Eigen|2|yes|111|8|15535|809|11748|0 |
| Eigen|5|no|108|6|14976|742|11528|16 |
| Eigen|5|yes|110|10|15568|905|9856|0 |

Three arms passed the pooled first galleries only. No rolling result passed all three criteria. The strongest rolling recognition within pooled false budgets was Eigen with untrimmed endpoints and separate distances. The first galleries gave 113 hits, 6 unfamiliar accepts and 76 false pairs out of 18348. Rolling recognition missed by 120 hits. Unfamiliar counts of 409, 68 and 416 per 33040 show two panel failures. The 15 wrong known accepts also matter. The highest recognition regardless of budgets was Gaussian with 0.25% trim and explicit endpoints, with 1480 unfamiliar accepts against a maximum of 991.

Adding one synthetic top-row observation shifted the untrimmed upper bound by 53.15 pixels on average versus 0.051 at 1% trim. At 0.25% the mean was 0.214 but the maximum was 79.35 pixels. This check measures the bounds only, not end-to-end recognition under corruption. The untrimmed result is unsuitable as a robust default. A next test should reject isolated pixels by connected support before measuring extremes. No independent data or hardware measurements.
