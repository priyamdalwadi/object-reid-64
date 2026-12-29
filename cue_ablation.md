# Which features are associated with persistent rejection?

Two reviewers checked this retrospective development diagnostic. Following [our earlier physical ablation](failure.md), use the [pose study](pose_fold.md) development data, the fixed 64-byte records with unchanged validity masks and no reuse of disabled fields. Zero-based columns are DINO 0, SigLIP 1, lightness 2/6/10, chroma 3/4/7/8/11/12, edge 5/9/13, coverage 14. Fit the original smooth classifier and refit without each individual group except coverage, without the whole Lab tail including coverage, and without both neural features. Use the same original training and calibration at start zero only. Report counts and cutoffs separately.

Reproduce the original decisions and identify the 67 pillows never correctly accepted across all shifts and starts from [the published counts](azimuth-ids.csv). Keep that group fixed. Decompose original standardized true logits including intercept and true-minus-best-rival differences in each 22-record known search. Partition failures into ranking, raw and confidence. Track new correct hits, lost hits and unfamiliar errors added and removed by spin and start. A rescue means at least one correct hit anywhere for an originally never-hit pillow. Also report hits at every start and any previously recognized items losing all hits. Baseline-selected groups are descriptive, and recalibration can change outcomes independently of feature content.

## Results

[Full counts](cue-ablation.csv), [score terms](cue-terms.csv), [paired events](cue-paired.csv), [identity changes](cue-changes.csv). Original control and pillow counts reproduced. Of 11792 known searches for 67 never-accepted pillows, 2552 missed rank, 6441 failed raw verification after ranking first and 2799 more failed confidence. True-minus-best-rival average score contributions for those 67 versus the other 54 were 0.17 vs 0.45 DINO, 1.37 vs 2.18 SigLIP, 0.18 vs 0.76 lightness, 0.68 vs 2.05 chroma, and -0.47 vs 0.95 edge. Only the edge term favored the rival on average in the never group. These cohorts were defined by outcomes.

| Omitted | Extra hits /68112 | Unfamiliar /251432 | False pairs /6961856 | Pillow hits /21296 | Rescued /67 | Lost /54 |
|---|---:|---:|---:|---:|---:|---:|
| None |41023|2102|40106|4165|0|0|
| DINO |39192|1798|41294|3738|0|1|
| SigLIP |40044|2135|23144|3780|1|2|
| Lightness |42952|3389|44110|4980|5|0|
| Chroma |25052|256|35002|1133|1|30|
| Edge |43946|2745|76802|4800|15|3|
| Lab tail |17759|763|79222|656|8|35|
| Both neural |30066|835|13178|1944|6|20|

Dropping edge gave 1141 new pillow hits but lost 506. Only one rescued pillow registered a hit at every starting angle. Unfamiliar pillow accepts increased by 493 new events minus 28 removed. Across categories both error rates exceeded one percent. Retain the control. The next question is whether the horizontal gradient changes with foreshortening and can be replaced by a more stable texture cue. No inference of causation or independent validation.
