# Train the last DINOv2 transformer block for quarter turns

Two agents reviewed this development plan. [Supervised contrastive learning](https://arxiv.org/abs/2004.11362) and [weight interpolation](https://arxiv.org/abs/2109.01903) motivate testing direct backbone adaptation with a midpoint control. This is a pair-of-views softmax loss. Earlier [patch statistics](patch_stats.md) kept all backbone weights frozen.

Run the unchanged 64-byte baseline and verify counts before updating. Cache all block 11 tokens for only the 960 original training images, float32 at 224. Verify frozen block 12 plus frozen output normalization against the full forward and check packed training parity. Keep dropout and stochastic depth disabled throughout. Update block 12 only. Seed 2026, original panel order, eight epochs, one update per 40-ID training panel (48 steps). Compute normalized global embeddings for all four views. Average cross entropy on 40 by 40 cosine matrices at temperature 0.07 between each adjacent view pair including wraparound and both directions. One positive per row and 39 different product IDs. AdamW 3e-5, weight decay 0.01, default betas, clip gradient norm at one. No checkpoint selection.

Evaluate final weights and arithmetic midpoint with original block weights. Recompute all embeddings and fit centering on training only. Keep 256 projected DINO signs, verify other 32 bytes unchanged. Refit smooth pair classifier and original calibration procedure per arm. Report training losses, shared parameter count, diagnostic DINO-only ranks before and after coding, first and rolling fused decisions, and both errors for original and extra development groups. Require at least 85% accepted at measured +/-90 degrees, under 1% each unfamiliar accepts and false pairs. Overfitting to 240 identities, losing signal in quantization and unseen category regression are risks. No fresh test.

## Results

[Run last_block.py](last_block.py) in CameraLab after patch_stats. [Training log](last-training.csv) and [all decisions](last-block.csv). RTX 2080 Ti, PyTorch 2.7.1+cu118, Transformers 4.51.3. Training updated 7089408 parameters (28357632 float32 bytes shared, replacing one block, no additional per-ID storage). Frozen block replay equaled full forward, minimum training cosine against cached features was 0.99999976 and all 15360 training record bytes matched. The original outcomes and unchanged 32-byte suffix checks passed. Mean online training loss fell from 0.9875 to 0.0239. Epoch eight had 1920/1920 correct training directions, a different task from open-set recognition.

| Extra products | DINO float first | DINO 256 signs first | Fused first | Accepted correct | Unfamiliar accepts | False pairs |
|---|---:|---:|---:|---:|---:|---:|
| Frozen |60852|58915|65030|41023|2102|40106|
| Midpoint |61869|60297|64807|40919|2178|75768|
| Trained |62644|61079|64688|37645|1438|89540|

Denominators are 68112 known, 251432 unfamiliar and 6961856 nonmate comparisons. The first two columns rank a centered query against normalized opposite-view means or their signs, without rejection. The float comparison is diagnostic only. The fused 64-byte records use independent gates. These rolling searches share images.

Training improved compressed DINO rank by 2164, including 1496 pillow gains net. But fused rank fell by 342 and accepted correct fell by 3378. Raw pair and confidence gates moved from 0.086 and 6.664 to 0.190 and 8.545 on separately fitted scales. Both adaptations violate the pooled pair limit. First extra galleries for the trained model had 435/704 correct, 17/2392 unfamiliar and 952/67408 false pairs. Original-category rolling compressed DINO rank rose from 10129 to 11015 of 11088 while fused accepted hits fell from 9218 to 9111.

The learned ranking improvement survives compression but does not give reliable rejection. Training explicitly against high-scoring unmatched products, including searches where the correct ID is absent, is a more direct objective than another closed-set ranking loss. No model promoted or fresh holdout accessed.
