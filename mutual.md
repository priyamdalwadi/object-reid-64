# Pooling visual details shared by opposing views

Two agents reviewed extraction and scoring. [LoFTR](https://openaccess.thecvf.com/content/CVPR2021/papers/Sun_LoFTR_Detector-Free_Local_Feature_Matching_With_Transformers_CVPR_2021_paper.pdf) motivates dual softmax matching. Here use that operation to pool frozen DINOv2 features with no geometry supervision. Unlike [part codes](part_codes.md), compress one vector per branch.

Use the 6216 verified [retrieval study](unicom.md) photos and [patch statistics](patch_stats.md) foreground mask, normalized block 6 and 12 patches. Require nonempty masks and nonzero vectors or stop. Compute the single-image query mean independently. For each possible enrollment pair within a quartet (positions 0 and 2, or 1 and 3), compare all valid patch cosines divided by 0.07. Multiply stable row and column softmax probabilities, then sum by row and by column and normalize weights separately on each face. Unit normalize weighted means, cache for enrollment only. Check swap symmetry, uniform cache parity, effective patch counts by orientation and thinness and local extraction time. A shared texture may suppress background or hide a distinctive detail seen from only one side.

Reproduce [dual gate](dual_gate.md) scaled score plus half original gap. Compare CLS to uniform patch means at each block and matched weighted enrollment with uniform single queries. Substitute by role after rotation, check query identity, and recompute training mean, blended metric, both smooth scorers and thresholds per arm using unchanged folds. Preserve SigLIP, Lab and opposing difference bytes. Same 64 bytes and >=85% accepted at measured +/-90 degrees with <1% each pair passes and unfamiliar accepts. First and rolling comparisons and fixed-raw retrospective budgets. No independent data.

## Results

[Extraction](mutual_extract.py), [effective support](mutual-support.csv), [scoring](mutual.py), [counts](mutual.csv), [hindsight budgets](mutual-budget.csv). All 6216 source hashes and pair angles passed. No empty masks or fallback. Swapped pooling matched within tolerance and single-photo descriptors matched the previous 6024-image cache at cosine above 0.9999. Enrollment-only substitution preserved the uniform query rows exactly. Local GPU extraction including reads and symmetry checks took 80.70 seconds excluding model setup. No edge timing.

Among 5347 wider images, 508807 foreground patches yielded summed effective counts of 292596 and 226085 at blocks 6 and 12. Among 869 thin images the corresponding counts were 30166, 21536 and 19106. Effective count is the reciprocal sum of squared normalized weights per image.

|DINO input|First correct /1408|First unfamiliar /856 and /832|First false pairs /66704|Rolling correct /68112|Rank first|Eligible|Unfamiliar /91672|False pairs /3447136|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Global|1027|15, 4|415|48359|66857|61182|878|17908|48719|
|Mean 6|1016|20, 4|470|47646|66894|62073|1097|19998|46231|
|Weighted 6|953|19, 3|459|45509|67043|62002|980|19954|45731|
|Mean 12|1022|17, 4|465|48141|66717|61639|975|19998|47550|
|Weighted 12|1010|18, 3|462|47448|66704|61423|959|20042|47609|

Global control counts and thresholds reproduced. No known winner errors were accepted. Weighting block 6 improved first ranks by 149 over its matched mean but lost 2137 hits and prevented 117 net unfamiliar accepts. Block 12 weighting lost 693 hits versus its mean. Both weighted models trailed global on every category and exceeded the pooled unfamiliar limit. Reject both replacements. No independent test.
