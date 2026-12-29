# Can matching-category supervision improve the 64-byte representation?

Two agent reviews before scoring. [Cross-dataset adaptation](https://www.sciencedirect.com/science/article/pii/S0925231220300564) motivates studying category transfer. We have labeled training views. Adapt the [KISSME-inspired metric](kiss_metric.md) before packing rather than the [final verifier](domain_winner.md).

Rebuild domain_winner family-disjoint halves of the 387 development products. All starts stay together. Within each fold evaluate all 22-item cyclic galleries and first galleries in one half. The opposite half supplies positive and same-category nonmate difference second moments per neural branch over four starts. Equal weight per ID, then per start and side and uniformly over other products in the panel. Compare assisted full (240 original training and 48 references at zero), equal blend of assisted and opposite-half moments, and opposite-half moments alone. Apply ridge and eigendecomposition after mixing. Same original centering throughout, seed and Lab bytes. Verify full assisted parity on original unsplit extra panels and split control ranks.

Refit each smooth scorer on 240 original training products at start zero. Separate 240 calibration products, cap 823/411840 pair passes and confidence above all absent winners. Report calibration drift, effective ranks, eligible correct winners, errors by fold and separate [hindsight diagnostic](mask_energy.md) per fold. Require >=85% correct accepted at measured +/-90 degrees, both errors <1%, 64 bytes per object. Both reviewers expect the blend to transfer best. Identities, categories and amount of pose supervision change together. Opposite folds exchange roles. Compare only matched galleries. No fresh validation.

## Findings

[Code](domain_metric.py), [decisions and cutoffs](domain-metric.csv), [effective dimensions](domain-metric-spectrum.csv), [retrospective diagnostics](domain-metric-budget.csv), where group denotes evaluation fold. Full control and split rank checks passed. Folds 0 and 1 used 192 and 195 opposite-half products respectively for adaptation. No wrong known accepts.

|Metric|First correct /1408|First unfamiliar /1688|First false pairs /66704|Rolling correct /68112|Rank one|Eligible|Unfamiliar /91672|False pairs /3447136|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Full|829|14|411|38145|65821|56356|478|16874|
|Blend|855|9|385|39347|66185|57488|463|15708|
|Target|818|4|408|37724|66137|57695|322|16456|

|Fold and arm|Correct|Eligible|Unfamiliar|False pairs|Pair cutoff|Confidence cutoff|
|---|---:|---:|---:|---:|---:|---:|
|0 full|20287|28148|325|8998|0.0921|6.4468|
|0 blend|20765|29031|299|8822|0.1113|6.4544|
|0 target|19328|28884|173|9042|0.1952|7.2516|
|1 full|17858|28208|153|7876|0.0921|6.4468|
|1 blend|18582|28457|164|6886|0.1528|6.5785|
|1 target|18396|28811|149|7414|0.2231|7.0563|

The blend gained 491 fixture, 349 pillow, 234 planter and 128 stool accepts. Unfamiliar accepts rose in fold 1 despite falling overall. Effective dimension rose from 178 to about 246 for DINO and 177 to 223-224 for SigLIP. The blend admitted at most 57488 correct under its raw cutoffs, 408 short of 57896 required before the confidence gate. Even choosing both thresholds from evaluation labels using the specified diagnostic yielded 45816 hits versus 44858 for full. Retain the blend as a development candidate only. The two folds train different models and use fewer competitors than the unsplit pool. No independent validation.
