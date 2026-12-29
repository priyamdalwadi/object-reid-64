# Height of horizontal edges and agreement between opposing views

Two agents reviewed this development plan. The [error audit](spin_errors.md) suggests storing the height of strong boundaries. Inspired by [transport distances for image retrieval](https://ai.stanford.edu/~rubner/papers/rubnerIjcv00.pdf), compare six corresponding quantiles of vertical gradient mass. This is a heuristic. White cutout boundaries may dominate. Similar opposing faces do not guarantee a similar side.

Use original [outline](outline_code.md) roles, controls, 192-bit prefix and smooth refits. On the original padded 448 RGB crop take the absolute 3x3 Sobel y derivative of grayscale. Sum over each row, including internal and silhouette edges. For fractions (i+0.5)/6 take first cumulative crossings. Express pixel centers relative to resized foreground box height, clip to [0,1]. Use the fractions themselves if total mass is zero. Encode original box log2(width/height) clipped to [-3,3] linearly in [0,1]. Average both enrollment vectors before rounding to bytes at scale 255. Eighth byte is raw cosine of unit uncentered SigLIP embeddings of the two enrollment views mapped from [-1,1] to [0,255]. Use nearest-even rounding and continuous query measurements.

Compare original, padded, heights, heights plus aspect, plus cosine main effect, and additionally all three distance features multiplied by max(0, decoded cosine). The two height features are log1p of mean and maximum absolute code differences. Aspect uses log1p of absolute difference. Zero unused bytes. Verify unchanged other bytes, padded and original parity. All arms refit weights and both thresholds on original roles. Report pooled, first, narrow and per-panel outcomes with specific errors for the previously inspected three unordered pairs, both directions. Keep every case. The three pairs are descriptive only. Retain 85% correct accepted at labeled +/-90 degrees and under 1% each for unfamiliar accepts and false pairs. No independent test.

## Results

[Run edge_height.py](edge_height.py) after outline_code and spin_errors from CameraLab. [All panels](edge-height.csv) and [selected confusions](edge-pairs.csv). Both controls and six original directed pair counts reproduced. All 6024 images had positive gradient mass. Fourteen of 36144 heights clipped, no aspect clipped, 849 views had width under half height. The narrow columns here use original box dimensions. Paired gains and losses use padding as reference.

| Code | Original correct /11088 | Extra correct /68112 | Narrow /12760 | Unfamiliar /251432 | Three pairs | False pairs /6961856 |
|---|---:|---:|---:|---:|---:|---:|
| Original |9218|41023|6890|2102|821|40106|
| Padded |9236|40929|6864|2084|821|40326|
| Heights |9149|41355|7295|2399|869|41008|
| Add aspect |9092|41203|7269|2334|869|42020|
| Add cosine |9158|41224|7255|1996|773|42328|
| Add interactions |9166|41221|7259|2031|773|43252|

Heights alone increased selected errors. Adding cosine reduced them by 96 versus heights plus aspect, and by 48 versus original. The green planter mismatch still passed all 176 opportunities in one direction. The stool pair dropped from 288 to 273 and the two-tone planters from 309 to 277. The total reduction was 106 unfamiliar accepts versus original, including 58 outside the selected pairs. Wrong known accepts fell from seven to zero, but raw false pairs increased by 2222. The cosine arm had 474/704 first-gallery hits, 21/2392 unfamiliar accepts and 430/67408 false pairs. Stools and planters still exceeded the rolling unfamiliar limit separately. No geometry arm left enough correct winners eligible for 85% recognition.

The cosine main effect changed decisions more than conditioning distances on cosine did. These data do not isolate cosine without geometry. The three pairs were selected for prior failures. Shifts are dependent. No replacement or independent test warranted.
