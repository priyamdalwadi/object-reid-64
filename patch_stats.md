# Can intermediate neural texture features transfer better?

Two reviewers approved eight development variants and the original control. [Huang and Belongie](https://arxiv.org/abs/1703.06868) used channel statistics to represent style. [AnyLoc](https://arxiv.org/abs/2308.00688) motivates aggregating local DINO features. Here test if surface patterns are more stable across a quarter turn than the final global token. Intermediate axes and deviations may not align with the final token when added.

Use the [original input](opposite_extract.py) and frozen DINOv2 base at 224. At one-based blocks 6 and 12 apply the model's final LayerNorm once to raw block outputs. Exclude CLS, require 256 patches. Use patches with at least half the 14 by 14 pooled pixels below 235 in at least one channel (0 to 255 units). L2-normalize patch vectors. Compute channel mean and population standard deviation separately over foreground patches. Normalize each vector, use alone or normalize its sum with unit final CLS. For fewer than two patches or norm under 1e-8 at either stage fall back to final CLS. Check recomputed CLS against cached global descriptors by cosine above 0.9999, and use cached CLS for baseline and fusion.

Reuse the [fixed development protocol](cue_ablation.md), 240 training and 240 calibration IDs, test original 252 and extra 387 at all existing starts. Refit training mean, same seed 2026 Gaussian signs in 32 bytes, verify unchanged SigLIP and appearance suffix. Refit smooth weights and numeric gates per arm, 823 calibration nonmates and zero unfamiliar accepts, on start zero. Verify original counts, report paired shifts, fallback, first and rolling decisions. Targets are 85% accepted correct at +/-90 degrees and less than 1% each error. No fresh holdout or edge hardware claims.

## Findings

Run [patch_stats.py](patch_stats.py) from CameraLab after azimuth and band_grad. Use --cached only for the same local extraction. The RTX 2080 Ti batch pass took 77 seconds including image reads and preprocessing, excluding model load, SigLIP and matching. Across 6024 images the lowest cosine with cached CLS was 0.99999976. At least two patches qualified on every image, with [no fallbacks](patch-support.csv). All 32-byte suffix checks and original counts passed.

[First and rolling results](patch-stats.csv). The table covers the 387 extra development products at four starts. Counts include correlated searches. Mix means a normalized sum with the final CLS before training-set centering.

| Descriptor | Ranked first /68112 | Accepted correct /68112 | Unfamiliar /251432 | False pairs /6961856 |
|---|---:|---:|---:|---:|
| CLS |65030|41023|2102|40106|
| Mean 6 |65387|39855|2050|38456|
| SD 6 |65040|39722|1923|42020|
| Mean 12 |65052|40252|1978|41668|
| SD 12 |65196|39773|2064|39226|
| Mean 6 mix |65120|41186|2247|40546|
| SD 6 mix |64971|40332|1969|41360|
| Mean 12 mix |64986|40688|2024|41228|
| SD 12 mix |65021|40248|1936|41822|

Mean 6 mix gained 362 accepted hits and lost 199. It tied CLS on first extra galleries at 482/704 and exceeded the unfamiliar budget there at 25/2392. It also had 7 wrong known accepts rolling. Mean 6 alone improved rank by 357 but lost 1168 accepted hits net. The highest raw eligibility of any variant was 55483, below the required 57896. No variant qualifies for independent testing. The encoders were frozen and only the comparison model was trained. This study leaves open whether directly training a feature extractor for identity could improve separation.
