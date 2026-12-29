# Training the neural metric on lookalikes found by a different cue

Two reviewers approved this development comparison. [Hard example mining](https://arxiv.org/abs/1604.03540) and [complementary samples](https://openaccess.thecvf.com/content/CVPR2022W/MULA/papers/Thomas_Emphasizing_Complementary_Samples_for_Non-Literal_Cross-Modal_Retrieval_CVPRW_2022_paper.pdf) motivate studying which negatives drive learning. Keep the [domain metric blend](domain_metric.md) two folds, training sources, equal-weight moments, calibration, galleries, hindsight diagnostics and 64-byte encoding. No changes to inference. No fresh validation.

For each training side, within its panel and start, exclude its ID then choose four different rivals. Resolve ties by panel order. Use the nearest opposing-view records by summed mean log absolute distances over Lab and edge (record64 columns 2:6), charging log(256) per channel per unsupported row before averaging over four rows. Alternatively mine by largest cosine in the other centered unit neural branch before projection, using its renormalized opposing mean. For each branch compare all negatives, half mass on all and half on Lab-mined, half on all and half on other-network mined, or Lab-mined only. Use uniform weights within each set per query. Mix before ridge. Same-family nonmates remain eligible per control.

Check exact blend reproduction, coverage, distinct directed pairs, rival family counts, recurring pairs, spectrum and error rates. Both reviewers expect mixed mining to better tolerate near duplicates. Require >=85% accepted correct at measured +/-90 degrees and <1% each raw pair and unfamiliar accepts.

## Findings

[Code](cross_mining.py), [results by start and fold](cross-mining.csv), [mining audit](cross-mining-stats.csv), [spectrum](cross-mining-spectrum.csv) and [retrospective counts](cross-mining-budget.csv). All calibrated control counts and cutoffs reproduced. No wrong known accepts.

|Negative selection|First hits /1408|First unknown /1688|First false pairs /66704|Rolling hits /68112|Rank first|Eligible|Unknown /91672|False pairs /3447136|Retrospective hits|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Blend control|855|9|385|39347|66185|57488|463|15708|45816|
|Half Lab|862|10|389|39622|66122|57835|485|16126|45978|
|Half other|860|11|367|39612|66288|57474|486|14828|45960|
|Lab only|879|13|379|40431|66151|57660|528|15554|45756|

Each cue selected 14688 rivals per branch counting source once and each training half once. Lab selected 4598 distinct directed pairs, 3410 more than once, and 92 selections were same-family. The other network selected 4242 distinct pairs for DINO and 4658 for SigLIP. No cutoff ties. Partial counts include every comparison with fewer than four shared bands before excluding self. Family counts are distinct within each panel. All reference and extra IDs have singleton families. Mean effective ranks for half-other rose from 246 to 257 for DINO and 224 to 231 for SigLIP.

Lab-only mining gained 277 fixture, 313 pillow, 176 planter and 318 stool accepts overall. Fold 0 lost 25 hits and 10 unfamiliar accepts while fold 1 gained 1109 hits and 75 unfamiliar accepts. Half-other improved correct accepts and reduced false pairs in each fold, but increased unfamiliar accepts in both. Under matched retrospective error budgets the largest gain was 162 hits for half Lab. Its raw eligibility fell 61 short of 57896 required even before the confidence gate. No arm reached the goal. These are dependent development galleries with different models per fold. No independent testing.
