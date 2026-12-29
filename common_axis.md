# Removing an appearance direction shared within a product group

Two reviewers approved this reference-assisted development study. [Common direction removal](https://arxiv.org/abs/1702.01417) in text embeddings motivates this visual adaptation. For each of the first six panels choose the first 12 unique families in training order not already used for reference in any earlier panel. Exclude every training spin belonging to these families from the global means, baseline scaler and classifier. Require at least two remaining spins per panel. For the four extra panels use their 12 designated reference objects. Assert disjoint coverage as in [reference training](richer_training.md).

Use all four cardinal views equally per reference, without rotating references at test time. For each neural branch let x be its feature minus the global mean from remaining training views. Let d be the reference mean minus that global mean. Compare unchanged x, x minus d, and removing half or all of the projection of x along d. Skip direction removal if norm below 1e-8. Apply before normalization to enrollment and probe. Preserve the 64-byte codec, including Lab fields. Reference arms require a known group at inference. Extra gallery members never update the center.

Freeze the baseline scaler from all pairs of remaining training data across arms. Refit [smooth loss](lookalikes.md) separately using equal panel weights, actual within-panel negative counts and half squared penalty divided by 480. Recompute zero-start gates from the same calibration roles. Verify the full original model and compare changes against the reduced control only. Evaluate all [development starts](pose_fold.md) plus the original zero-start groups. Report shared setup, score drift, both errors and ranking. Removing common features may erase useful detail.

## Results

[Counts and gates](common-axis.csv) and [reference directions](common-axis-groups.csv). The original baseline reproduced. Remaining fit panels held 23, 24, 26, 28, 28 and 28 spins. Shared setup requires 48 reference photos per group, summarized by two float32 vectors (6144 bytes per group), in addition to model parameters. No reference images or reference codes are needed at inference. Use the same group for reference selection when packing and searching. Every arm retains 64 bytes per enrolled object.

| Method | Original hits /11088 | Extra hits /68112 | Extra rank /68112 | Extra unfamiliar /251432 | Extra false pairs /6961856 |
|---|---:|---:|---:|---:|---:|
| Historical full fit |9218|41023|65030|2102|40106|
| Matched reduced fit |9525|42760|64602|2802|37818|
| Reference mean |8883|39659|65042|2214|32450|
| Half removal |9222|41855|65053|2745|34606|
| Full removal |8848|40037|65183|2284|30470|

Full removal gained 581 correct rankings versus the matched control but lost 2723 accepted hits. The raw and confidence gates moved from 0.124 and 6.571 to 0.290 and 7.265 on their respective scales. Every extra category lost recognition with full removal. First galleries had 473/704 hits and 21/2392 unfamiliar accepts versus 492 and 27 for the reduced control. Full removal cut pillow pair errors from 11638 to 7876, but correct hits fell from 4604 to 4050. All four reduced-fit settings had 14 wrong known accepts across the extra starts. None reached the target. Keep the original general model and avoid adding reference requirements on this evidence.
