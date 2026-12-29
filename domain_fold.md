# Does training on different objects of the same kind help?

Two reviewers approved this development diagnostic. Prior [domain adaptation work](https://users.ics.forth.gr/~argyros/mypapers/2020_10_ISVC_Galanakis.pdf) motivates testing category shift. Here we use labels and adapt the comparison weights and gates. [Earlier reference fitting](richer_training.md) kept the original calibration data and tested one orientation.

Verify the original [azimuth](azimuth.md) counts and unique product families of all 387 extra IDs. Sort each category by SHA256 of "domain-v1/" followed by spin ID, split into two halves with the larger first, alternate evaluation halves. For each fold take the first 24 remaining IDs per category for calibration, the rest for fitting. Keep all orientations together. Use 22-product rolling galleries within the evaluation half and separately report first galleries. Every ID is evaluated in one fold. Different folds reuse products for other roles. This is a matched comparison on smaller panels with different competitors. No fresh validation.

Freeze original DINO, SigLIP, band codes, 64-byte serialization, means and scaler. Source is the original 240 training products, six panels, start zero. Compare the original smooth head with original thresholds and with pooled or category-specific target thresholds. Compare a pooled adaptation with pooled and category thresholds and a category-specific adaptation with category thresholds. Each refit gives equal total mass to source and target, equal weight to target categories included, and equal weight to each target query across four starts. Same-start log-mean-exp over all other objects in its panel (39 source, as few as eight target). Keep source L2. Check gradients.

Recalibrate using all four starts of the 24 calibration objects per included category. Allow floor(nonmates/500) pair passes and require top plus half gap strictly above every unfamiliar winner, rejecting ties. Only two unfamiliar IDs per shift makes maxima unstable. Category-specific methods assume known category. Expect improvement on pillows if category shift dominates. Report first and rolling counts, rank, eligibility, errors and fold differences. Require at least 85% correct accepted at +/-90 degrees and under 1% each for unfamiliar accepts and false pairs.

## Findings

[Run domain_fold.py](domain_fold.py) from CameraLab. [Decisions by fold, category and angle](domain-fold.csv) and [fits](domain-fit.csv). Full azimuth decisions reproduced before splitting. The ten adaptations converged, with maximum gradient below 5.7e-8 and finite difference discrepancy below 1.6e-10. Per fold there were 9 or 10 stool products for training, 14 or 15 planters, 36 or 37 pillows and 37 light fixtures.

| Head / calibration | Rank first | Correct /68112 | Unfamiliar /91672 | False pairs /3447136 | First correct /1408 |
|---|---:|---:|---:|---:|---:|
| Frozen / original |64597|40581|506|19800|882|
| Frozen / pooled |64597|26715|105|3432|569|
| Frozen / category |64597|36397|563|3938|772|
| Pooled / pooled |64971|26158|279|4642|562|
| Pooled / category |64971|36416|1084|7370|791|
| Category / category |65077|35695|1186|6974|749|

On the same evaluation galleries the frozen baseline gave the most correct accepts. Holding the category calibration procedure fixed, category fitting added 480 correct first ranks but lost 702 accepted correct matches and added 623 unfamiliar accepts. Pillows improved from 4910 to 5211 hits with 364 rising to 882 unfamiliar accepts. Category fitting with category calibration had 941/46632 unfamiliar accepts in fold zero and 245/45040 in fold one, plus 44 accepted wrong known searches overall. Even the original frozen model had 273 unfamiliar stool accepts. The full azimuth baseline and this split baseline have different competitors and denominators.

Training with a few same-category examples did not rescue the original features under these gates. This does not test a new feature extractor or establish that larger-scale retraining cannot help. None qualifies for independent validation.
