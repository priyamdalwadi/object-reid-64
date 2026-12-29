# Independent ABO transfer with frozen learned confidence

Two reviewers approved one setting from [the registered criterion](confidence_floor.md). Use the within-panel raw matcher and average of 19- and 49-input confidence logits. Freeze raw threshold 0.6496707008863069 and confidence threshold 1.0080811311588265. Verify the training-only rebuild, exact thresholds and prior development counts before opening new features. No labels for inference. Keep 64 bytes per enrollment, shared models extra. Single gallery of 22 per group with 0 and 180 views per product. Probe separately at labeled 90 and 270. See [ABO credits](abo.md) and [spin angle source](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html).

Apply the [previous metadata and image filters](family_transfer.md) in a separate folder, excluding all prior local images including family-new and all existing spin manifests. Use each specific category with at least 32 remaining family representatives by the prior screen. Exclude generic HOME and HOME_FURNITURE_AND_DECOR, which mix types. In order take TABLE, HOME_MIRROR, HEADBOARD, CABINET, BED, LIGHT_FIXTURE, WALL_ART, RUG. The counts available before downloading are 46, 73, 45, 37, 33, 41, 332 and 221. Table is represented in training. Light fixtures were used in earlier project studies. The others are outside the four training categories. Apply the same first-in-hash-order scan to 32 complete unique families per category. Screen all four views against previous IDs only by SHA and dHash at distance four. This may remove genuine lookalikes. Keep incomplete categories without replacements and flag planned test incomplete. Below 23 IDs mark unevaluable. No appearance-based exclusions after the screen. Include edge-on views and failed probes in denominators.

Freeze manifest before scoring. First pooled require 300/352 correct, at most 1/160 unfamiliar and 109/10912 wrong pairs. Also require 9575/11264, at most 51/5120 and 3491/349184 across all cyclic shifts. Report all categories, both directions, shared-identity dependence and unique offending objects. Only 80 first unfamiliar IDs. No population claim. No tuning on these identities.

## Pre-score audit

[Selection](confidence_pool.py) against 7980 earlier local photographs yielded [208 IDs, 832 unique files](confidence-manifest.csv). No SHA repeats within or across identities, and no spin overlap with the prior new-family test. Six groups reached 32: tables, headboards, cabinets, beds, light fixtures and rugs. Near-match exclusions in their inspected prefixes numbered 0, 1, 1, 0, 2 and 0. The screen excluded 64/73 mirrors and 325/332 wall art candidates. The remaining 9 and 7 cannot form a 22-object gallery, so both are unevaluable. The eight-category check is incomplete irrespective of outcomes. No substitution or inference about omitted identities.

Both reviewers rechecked the [scorer](confidence_transfer.py). Require full pair support for all eligible groups before any evaluation, fail closed on missing data, allow within-spin symmetry but never cross-spin duplicates. Score only the six complete galleries. Report descriptive pooled counts with the original rate requirements (225/264 known, at most 1/120 unfamiliar and 81/8184 nonmate passes; rolling 7181/8448, at most 38/3840 and 2618/261888). These cannot replace the original planned test.

## Independent results

[Counts and directions](confidence-transfer.csv). The frozen reconstruction matched all selected development counts and numeric cutoffs. No fallback crops or invalid comparisons. The gallery columns, feature differences, top scores, confidence decisions and nonmate counts were checked again in original query order. The six complete groups failed the pooled targets. Mirrors and wall art were unevaluable.

| Category | First hits /44 | First unfamiliar /20 | First false pairs /1364 | Rolling hits /1408 | Rolling unfamiliar /640 | Rolling pairs /43648 |
|---|---:|---:|---:|---:|---:|---:|
| Table |41|0|3|1282|0|88|
| Headboard |5|0|162|140|0|5038|
| Cabinet |21|1|3|691|14|132|
| Bed |24|1|48|782|57|1650|
| Light fixture |22|0|3|754|0|66|
| Rug |43|0|6|1289|0|176|

First galleries yielded 156/264 correct accepted (59.09%), 2/120 unfamiliar accepts (1.67%) and 225/8184 false pairs (2.75%). Across shifts there were 4938/8448 correct (58.45%), 71/3840 unfamiliar accepts (1.85%) involving eight distinct probe IDs and 7150/261888 false pairs (2.73%). Twelve rolling wrong known accepts were all cabinets. The first galleries had none. Unfamiliar accepts all came from cabinets and beds. Headboards contributed 162/225 first pair errors and showed strong directional variation with 14 versus 126 rolling hits across signs.

Tables and rugs passed both point checks, with only ten first unfamiliar IDs each. No generalization guarantee. Among 255 first correct leaders, 24 failed pair verification and 75 failed confidence. Weak transfer across products remains despite strong development scores. The two independent sample collections differ, so comparing aggregate scores to the previous method on other identities cannot isolate an algorithm effect. Keep the new sample closed to tuning.
