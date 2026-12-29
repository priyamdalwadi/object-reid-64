# Higher-resolution local descriptors

[Anyloc](https://arxiv.org/abs/2308.00688) combines self-supervised features with aggregation for place recognition. Here test foreground residuals for object identification. Two reviewers checked this development design. Replay [fixed smooth transfer](fixed_transfer.md) with the original 224 DINOv2 global vector, then replace only that vector with 448 global, mean foreground patches, VLAD residuals, or unit-normalized concatenation of unit global and unit residual vectors. Retain 256 Gaussian signs for DINO (seed 2026, new projection for each width), unchanged SigLIP and Lab bytes. Refit means on training views and smooth scoring and gates as before.

Use the original 448 canvas, DINOv2 base final normalized output, CLS followed by 1024 patches. Select patches with at least half their 14 by 14 pixels below 235 in any RGB channel. If none qualify use the first maximum. L2 normalize patch vectors individually. Sample up to 16 valid patches without replacement per training image in original training role order (seed 2026). Fit eight Euclidean KMeans centers with seed 2026 and three starts. Assign all selected patches to nearest center, sum their residuals per center, normalize each sum and normalize the concatenation. Leave zero residual blocks zero, abort for entirely empty descriptors. Use equal weight for the two unit blocks in fusion before shared centering.

Audit masks, assignments, model cost, ordering, unchanged record fields, original counts and [hindsight ceilings](gate_limit.md). The old crop can lack true fine detail and new projection dimensionality confounds feature effects. Time the local batch workflow separately from training the codebook. No sealed images or device performance claims.

## Results

[Per-panel results and separate bounds](patch-residual.csv). Original scores reproduced at the level of saved decisions, counts and thresholds. SigLIP and Lab tails matched. The 960 training frames supplied 15360 patches. Every codeword had training support (minimum 947 samples). All 4476 images had at least 15 eligible patches, with no mask fallback. Each center was used in at least 501 images. Of 35808 image-by-center blocks, 16864 were empty.

| Descriptor | Original hits /11088 | Extra hits /17028 | Extra rank /17028 | Extra unfamiliar /62858 | Extra false pairs /1740464 |
|---|---:|---:|---:|---:|---:|
| 224 global |9218|9593|16719|596|8514|
| 448 global |9235|9664|16712|608|8558|
| 448 mean |9083|9340|16701|540|8756|
| 448 residuals |8652|9154|16780|527|10230|
| 448 fusion |9051|9466|16768|552|10802|

Higher resolution added 71 accepted hits but also 12 unfamiliar accepts. Its first extra galleries matched the original 114/176 hits and 5/598 unfamiliar accepts. Stools alone had 340/6030 rolling unfamiliar accepts. Residuals gained 61 correct rankings but lost 439 accepted hits versus baseline. The three local variants had zero wrong known accepts versus seven with either global vector. No extra panel passed its separate retrospective bound under any variant. Keep the original for now.

On the local RTX 2080 Ti the dictionary pass took 49.3 seconds. The combined 448 extraction pass took 215.3 seconds for 4476 images in batches up to eight, about 48.1 ms per image amortized including file reads, preprocessing, GPU work, aggregation and transfers. This excludes the separate SigLIP and matching stages and is not single-frame or Jetson latency. DINO float32 projection storage is 786432 bytes for global or mean, 6291456 for residuals and 7077888 for fusion. Residuals and fusion also require 24576 shared center bytes. DINO mean storage is four bytes per descriptor dimension (768, 6144 or 6912). The encoder weights are shared and unchanged.
