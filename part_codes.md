# Can eight local codes retain detail at 90 degrees?

Both agents reviewed before running. [PatchCore](https://arxiv.org/abs/2106.08265) motivates diverse patch selection and our [uncompressed correspondence study](local-study.md) motivates matching patch sets. Test whether details recur across viewpoints, without assuming physical patch correspondence.

Use the [same development data](patch_stats.md), masks and DINOv2 unit patches at blocks 6 and 12 separately. Subtract the training foreground patch mean per block then normalize again. For each image select four patches by nearest to its centroid followed by cosine farthest-first, or start with the patch most similar to any in the opposite enrollment view and diversify within the top half by this similarity (round up, retain at least four when available). First index breaks ties. Cycle short selections. Abort on empty masks, since previously every image had support.

Replace DINO bytes with four 32-bit Gaussian sign codes per face, shared seed 2026, and preserve SigLIP and Lab. Decode only the stored codes, ignore repeats after first, compare against all unit projected patches of a single probe. Replace global DINO score with four inputs. Average maximum cosine in each direction separately, mean of best two unique gallery-code maxima (one if necessary), and fraction of unique codes participating in mutual first-nearest matches. No gallery locations or masks stored.

Reproduce original, refit smooth and both gates per arm. Keep original and extra development panels, all starts and directions, first and rolling galleries. Check shortages, thin views, duplicate codes, accidental matches by query support (<32, 32-95, 96+ patches) and compute. With 22 gallery entries and N query patches this costs up to 176 N dot products of length 32 per search. More patches may raise chance maxima. Stable selection might improve repeated motifs, but a side may hide both selected surfaces. Require >=85% correct accepted and <1% each absent and pair error at 64 bytes. No independent validation.

## Results

Rolling development counts include repeated searches.

|Selection and block|Original hits /11088|Extra hits /68112|Extra absent accepts /251432|Extra false pairs /6961856|Extra rank first /68112|
|---|---:|---:|---:|---:|---:|
|Global control|9218|41023|2102|40106|65030|
|Diverse 6|8962|40381|1953|37752|64995|
|Shared 6|8274|37841|1434|37950|65056|
|Diverse 12|9144|40625|1986|38962|65020|
|Shared 12|8710|39023|1785|41184|64937|

Diverse 12 lost 398 extra correct accepts and doubled wrong known accepts from 7 to 14. Its first extra galleries gave 475/704 correct, 20/2392 unfamiliar and 356/67408 false pairs. Shared 6 saved 668 unfamiliar errors but lost 3182 correct accepts, despite ranking 26 more searches correctly. No promotion.

Extra control recognition by increasing patch support was 7390/10098, 19457/32142 and 14176/25872. Unfamiliar accepts were 0/41351, 936/114778 and 1166/95303. Diverse 12 gave 0, 878 and 1108 unfamiliar accepts respectively. High support coincided with higher false acceptance even without local matching. Categories and viewing angles differ across bins. These counts cannot identify occlusion or prove a causal effect. Strata summed to full counts for every arm.

The first two runs stopped on reused variables for the training index and selection mode. Separate names fixed both. The complete rerun reproduced the control and patch counts. Minimum support was two patches. Two of 614 narrow evaluation enrollment faces and zero of 2986 other faces had under four patches. Repeated codes also appeared on wider objects. A record with mixed widths can appear in both support rows. SigLIP and Lab bytes stayed identical. Extraction including training mean and selection took 99 seconds locally, excluding model load and scoring. No device or independent validation.

Run [part_codes.py](part_codes.py) in CameraLab after patch_stats. [Decisions](part-codes.csv), [query sizes](part-codes-size.csv), [enrollment support](part-codes-support.csv).
