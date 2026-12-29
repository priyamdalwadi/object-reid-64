# Learn which differences survive projection

Two agents reviewed before training. Inspired by [KISSME](https://www.tugraz.at/fileadmin/user_upload/Institute/ICG/Documents/lrs/pubs/koestinger_dagm_13.pdf), contrast second moments of genuine and wrong differences. The [previous physical discriminant study](invariant.md) and [category head adaptation](domain_fold.md) addressed related questions.

Use [the smooth ABO protocol](cue_ablation.md). For each neural branch center with the original 240-ID training mean. Normalize each view and compare unit-normalized opposing enrollment mean with each single side. Compute uncentered difference second moments separately for same ID and every same-panel other ID at start zero. Both sides have equal weight and every training identity has equal total mass in each moment regardless of panel size. Compare six original panels alone and with four extra 12-ID reference panels (verify singleton families). Only the metric sees these additional examples.

Use the same diagonal ridge for both moments, average of their traces divided by 768, avoiding artificial differences on jointly unseen directions. In float64 subtract inverse negative moment from inverse genuine moment, symmetrize and clip negative eigenvalues to zero. Normalize trace to 768. Test this metric alone or blended equally with identity and compare with the unchanged control. Report retained spectrum and effective rank. Fold the symmetric square root into the seed-2026 projections after enrollment pooling. Positive scalar normalization before projection cancels under sign encoding and normalized query projection. Keep 32 DINO, 16 SigLIP and 16 unchanged Lab bytes. No reference bank at inference.

Refit the smooth scorer on original training only and recalibrate per arm. Verify control, original and extra starts, first and rolling galleries, both errors and rank. Require >=85% correct accepted at +/-90 degrees and <1% each absent and raw pair error. Both reviewers expect the identity blend to resist overfit. Gains only in reference-assisted models would motivate collecting similar training data. No unseen-category claim or fresh validation.

## Development outcome

Rolling galleries reuse the same objects. Original and extra correct denominators are 11088 and 68112.

|Training / metric|Original hits|Extra hits|Extra rank first|Extra absent /251432|Extra false pairs /6961856|
|---|---:|---:|---:|---:|---:|
|Original control|9218|41023|65030|2102|40106|
|Original full|9092|37750|65888|1277|29018|
|Original blend|9526|40545|65774|1743|30008|
|Assisted full|9291|39032|66046|1600|33286|
|Assisted blend|9251|40102|65612|1708|37730|

All variants improved extra ranking and both false-match rates but accepted fewer genuine matches. Known wrong accepts fell from seven to zero. Adding reference examples to full increased hits by 1282 but also increased both kinds of error. Adding references to the blend lost 443 hits. The original blend cleared original pooled targets (9526/11088, 16/10080, 1276/454608). Its extra first galleries had 477/704 correct and 18/2392 absent accepts. No promotion.

Control reproduced and Lab bytes stayed identical. Both neural branches retained 234 eigenvalues above 1e-8 on original training, 278 with extra examples. Full metric participation ratios were 155 to 178. No extra runtime projection bytes or category labels. Run [kiss_metric.py](kiss_metric.py) after pose_fold from CameraLab. [By start](kiss-metric.csv) and [spectrum](kiss-spectrum.csv).

## Follow-up protocol

Two agents reviewed an equal-budget diagnostic. Replay all five arms and verify all counts and thresholds. Apply [the same retrospective limits](risk_limits.md) to both groups with unique winners, intact ties and denominators. Report raw and confidence separately, pooled monotone upper bounds with both constraints and separate panel/start relaxations. Check feasible outcomes are covered. Stronger ranking may coexist with poor discrimination of unknowns. No tuning or validation.

## Equal-budget audit

[Replay](kiss_limits.py) reproduced all 220 rows and both archived control bounds. [Full counts](kiss-limits.csv). Percentages of 68112 extra known searches, using development labels in hindsight only.

|Metric|Rank|Raw only|Confidence only|Shared upper bound, both constraints|Separate raw bound|Separate monotone bound|
|---|---:|---:|---:|---:|---:|---:|
|Control|95.48|84.54|62.88|65.17|88.24|71.31|
|Original full|96.73|85.85|63.46|67.48|91.06|72.92|
|Original blend|96.57|85.50|63.81|66.84|90.34|72.45|
|Assisted full|96.97|88.86|62.26|67.21|91.20|72.63|
|Assisted blend|96.33|87.59|62.84|67.22|90.50|72.34|

With the pair budget alone the assisted full metric retains 60521 correct winners versus 57581 for the control, clearing 57896 required. This is an oracle diagnostic with no unknown constraint. Under both budgets a shared monotone rule in top score and gap with a global raw floor is bounded above by 45965 correct for the best of the five bounds. Even separate panel/start monotone rules ignoring the pair constraint cannot reach 85%. Investigate information outside these two statistics for deciding if a winner is genuinely present. Do not deploy oracle cutoffs.
