# Does expanding narrow rows reveal useful surface detail?

Both agents reviewed this development study. [Nonlinear shape normalization](https://www.sciencedirect.com/science/article/pii/S0031320305002153) motivates testing a simple row transformation on the [previous square crop](square.md). This heuristic may expose detail to more patches but cannot reconstruct occluded surfaces. It can distort handles, slats and pattern spacing.

Use original quarter_extract mask (threshold, close, connected components and fallback). Compare cached native, square, row-normalized square and normalized equal sums of unit native and row embeddings for each network. Resize the masked box to 420 square by INTER_AREA, mask by nearest neighbor, on white 448 canvas. For each row of the square use the inclusive first to last mask pixel. If fewer than eight pixels in span retain the square row unchanged, with empty rows white. Otherwise map output endpoints to span endpoints with linear interpolation. Retain interior gaps. Apply in every role. Record mask fallbacks, short and empty rows, and number of stretched rows. Thin means original query box width less than half its height. Stratify known searches by thinness and record whether either enrolled view is thin. Use original query thinness also for unfamiliar and pair denominators. Never gate on this information.

Use the same 240 training, 240 calibration, 252 original and 387 four-start extra development products as [patch statistics](patch_stats.md). Preserve 64-byte packing including all 16 Lab/edge bytes. Refit means, smooth head and numeric thresholds for each arm. Require native parity. Report first and rolling results and both errors. Keep 85% accepted at +/-90 degrees, under 1% false pairs and under 1% unfamiliar accepts. No holdout access.

## Findings

[Run row_warp.py](row_warp.py) after patch_stats and band_grad from CameraLab. [Full results](row-warp.csv), [query strata](row-strata.csv), [crop checks](row-support.csv). Native decisions and thresholds reproduced. The 16-byte appearance suffix matched throughout. The two transformed inputs together took 151.5 seconds on the RTX 2080 Ti for 6024 views including reads, both networks and transfers, excluding model loading. Blending needs two passes per network. There were 849 thin inputs, zero mask fallbacks, 2513 empty rows, 37175 short nonempty rows and 2460513 stretched rows out of 2530080.

| Input | Original correct /11088 | Extra correct /68112 | Thin extra /12760 | Extra unfamiliar /251432 | Extra false pairs /6961856 |
|---|---:|---:|---:|---:|---:|
| Native |9218|41023|6890|2102|40106|
| Square |9235|41302|6918|2307|36652|
| Row |7198|37821|6514|2163|28094|
| Blend |8962|40634|6841|2299|37356|

Square gained 1254 and lost 975 rolling hits overall, with only 28 net extra hits on thin queries. It failed the first galleries (477/704, 25/2392 unfamiliar, 322/67408 pairs). Row normalization reduced pair passes but lost 3202 correct accepts net. No variant met recognition.

Under native inputs, 2100 of 2102 unfamiliar accepts were on queries at least half as wide as tall, or 2100/198269 versus 2/53163 on thin views. Among 27089 missed known searches, 5870 were thin and 21219 were wider. Thinness correlates with category, orientation and identity. Dependent shifts do not establish a causal effect. Expanding narrow inputs alone is unlikely to address the overall failure. Retain the baseline.
