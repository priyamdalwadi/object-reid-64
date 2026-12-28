# Winner rejection development

All six previously reported panels are development now. Prior [chair](quarter.md) and [transfer](transfer-study.md) results stand. Three agents reviewed the design. Motivated by [nearest-neighbor open-set rejection](https://doi.org/10.1007/s10994-016-5610-8) and [tail models](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w6/papers/Gunther_Toward_Open-Set_Face_CVPR_2017_paper.pdf). No novelty claim.

One single-view experiment. Keep frozen log-base scores and raw 4.254668616680733 pair cutoff. Keep the unique top identity or abstain. Compare original, raw-only recalibration, runner-up gap, raw plus gap, and a learned winner gate. Shared auxiliary bank uses 128 training fronts and 256 sides. Normalize candidate and probe independently against top 16 bank matches using SD floored at one. Learned inputs are top, gap, both external z scores, robust separation from the other 21 (MAD floored at one) and the two winning neural similarities. Train standardized balanced logistic C=0.1 on correct versus other winners. No cached per-ID statistics. Leave one entire category out, including all chair panels together. Fit learned gate on remaining categories, calibrate from nested out-of-category predictions within those categories. Set rejection above the largest eligible unknown confidence on calibration, including for unlearned alternatives. Raw pair errors measured before gallery veto. Report every category, pooled counts and both directions. Expect fewer unknown accepts with some recognition cost. Development estimates on four categories only.

[Outcomes](rejection.csv). Original 253/264 correct with 34/600 unknown accepts. Recalibrating raw scores reduced accepts to 2/600 but kept only 129 correct. Gap 110 and 1, sum 128 and 1, learned 98 and 3. No approach passed. Restricting acceptance alone cost too many genuine hits. The pair error count was 8/18744 for recalibrated raw and 60/18744 otherwise.

## Opposing views on catalog objects

Two reviewers approved a follow-up. Reuse the six old ABO panels, each 22 enrolled and 100 absent. Train on non-held categories only, including all views of their absent identities. Keep existing chair-trained shared projection and means, so this measures adaptation across panels, with prior chair supervision. Compare one photo with 0 and 180 averaged before packing as in [ALOI](turn.md). Use panel-local positive and negative pairs among all 122, standardized logistic regression, equal mass per class and category. Each outer fold holds out one of four categories. Each inner fold trains on two of the other three and predicts on the third. Use inner predictions to set a raw pair floor and an additive winner confidence threshold (top or top plus half gap) separately at strict below 1%, pooled and worst category. Reject ties and never reassign. Retain 64 bytes. Expect pose pooling to help side views but shared styles may confound. No new validation.

[Results](opposite-results.csv). No crop fallbacks. At most 190/264 correct, with 4/600 unfamiliar accepts but 434/18744 individual false matches. Pooled raw-only calibration with one front gave 130 correct, 5/600 and 8/18744. No pass.

## Domain centering

Two agents reviewed this development test. Each panel has 122 IDs (600 total absent over six). Reserve last 12 per panel as a shared calibration reference, fronts only. No reference ID used in training, mining, threshold selection or evaluation. Compare original, equal blend and reference mean for neural sign projection and continuous probes. This assumes a known category at deployment with 12 separate example photos and 6144 bytes of shared means per domain replacing original centers. No extra per-object storage. The test addresses broad category bias after [domain calibration work](https://qmro.qmul.ac.uk/xmlui/bitstream/handle/123456789/103871/Gong%20Feature-Distribution%20Perturbation%202022%20Accepted.pdf). Small reference samples may be noisy.

Use the same nested held-category design and one or two views. Compare baseline regression and additional hard pass as on the turntable. Use pooled inner strict 0.2% raw pair budget AND strict 1% winner budget on raw or raw plus half gap. Same unique winner. Evaluation targets remain 225/264, at most 5/528 and 171/17160 (34/17160 for the stricter training budget).

[Results](center.csv). Half centering with opposing views and hard training accepted 223/264 known with 4/528 unfamiliar accepts and 31/17160 wrong pairs using the gap. This missed recognition by two. Removing the gap got 227 correct but accepted 6 unfamiliar objects. No pass. Sofas had just 19/44 correct in the former method.

## Reference score calibration

Two reviewers approved a development comparison of panel-specific affine transforms. Keep half centering, two enrollment views, hard pass and nested gates above. For the 12 adaptation IDs require all four views. For each pair of reference identities, center using only the other ten, collect their 4 impostor comparisons and average repeated genuine scores per probe over pairings. Reference calibration therefore uses 10 fronts versus 12 for evaluation. Only 12 independent IDs. Use all 12 to center actual scoring. No gallery-dependent parameters.

Compare unchanged, genuine median subtraction, genuine median with scaled MAD, nonmate mean with SD, and nonmate mean with genuine-minus-nonmate median separation. Floor scales at 1 logit, fail closed if median separation is nonpositive for the separation arm. Apply before both thresholds. Same raw and half-gap alternatives. Select by most correct among pooled passes, then highest minimum category recognition, fewer unknown accepts, fewer false pairs and listed order. Publish failures by category. No claimed independent result here.

If a candidate passes, lock weights and gates before new validation. Use the [transfer](transfer-study.md) family and hash order, screen all four views against previous photos including back views, with LIGHT_FIXTURE, PILLOW, PLANTER, STOOL_SEATING in order. First 22 eligible gallery, next 100, 100, 55, 45 respectively as absent, last 12 for reference per panel. No replacement categories. If short, report incomplete. Both quarter turns per enrolled ID, one alternating quarter turn per absent starting at 90. Targets 150/176, at most 2/300 and 102/10296. Report each group. One primary. This evaluates calibrated single-category use with a shared setup cost of 48 labeled photos per panel, no mixing categories at inference.

[Development comparison](reference.csv). Selected genuine median with scaled MAD and half gap. 246/264 correct (123 each direction), 5/528 unfamiliar accepts and 54/17160 false pairs. Pooled development pass only. Tables failed both error rates separately. Two agents reviewed validation. The [lock](final-lock.csv) uses all four held-category predictions for gates and all six development panels for final fitting. Refitting may shift logit scales. No change after scoring.

## Separate exploratory transfer checks

Two agents reviewed use of the frozen final-lock scorer without any test feedback or tuning. Reuse old 22 black chairs and earlier 88 chair calibration objects (12 reference, 76 absent, reduced from proposed 100 to avoid fitting IDs). These objects were used for prior development. Use 0 and 180 enrollment, both side probes, unknown alternating. For 60 black sneaker listings, first 22 enrolled, next 26 unknown, final 12 adaptation, ordered by SHA256 of listing ID. Use photos 0 and 2 as enrollment, 1 and 3 probes, unknown alternating. For NiVe use existing sorted mixed-camera select with n=300, first 22 gallery and corresponding 22 probes, last 300 absent queries. Use 12 training identities for calibration. One photo each side, repeat slots internally but never count repeats as observations. Shoes and cars have unmeasured angles. No pooling. Use same thresholds across all. Risks include repeated product styles and unsegmented night scenes.

**Shortfall before evaluation.** Of 175 available pillow candidates, 42 excluded by the near-duplicate rule, leaving 133. Two agents reviewed the incomplete test. Preserve 22 known and last 12 reference IDs, 99 rather than 100 unfamiliar pillows. Other quotas met. No replacements. Empirical targets at least 150/176 known, at most 2/299 unfamiliar and 102/10274 pairs. Original 300-unknown protocol incomplete regardless of outcome.

## Locked validation failed

[Counts](final-results.csv). All 88 two-photo records were exactly 64 bytes, shared neural weights, domain centers, gates and index excluded. Four separate 1408-byte galleries. No foreground fallbacks. SHA checks, reversed gallery and independent count assertions passed. Original 300-unknown sample incomplete.

| Category | Correct accepted | Unknown accepted | False pairs |
|---|---:|---:|---:|
| Light fixtures | 25/44 | 0/100 | 703/3124 |
| Pillows | 19/44 | 15/99 | 1411/3102 |
| Planters | 37/44 | 1/55 | 2/2134 |
| Stools | 42/44 | 2/45 | 6/1914 |
| Pooled | 123/176 | 18/299 | 2122/10274 |

Rank one was 173/176. All accepted known IDs were correct, but 53 probes were rejected. Both individual thresholds and gallery rejection failed. These are [ABO](abo.md) catalog spins. The 90-degree offset comes from the 72-position spin index. It is not an independent angle measurement or a cross-session test.

[Old-domain checks](transfer-check.csv). Chairs 36/44, 0/76 unfamiliar, 36/2596 false pairs. Sneakers 16/44, 1/26, 1459/1496. Night vehicles 4/22, 182/300, 7030/7062 with 12 known wrong assignments. No repeated file digest within each sample. Similar styles may remain. Original chair calibration photos were reused for diagnostic support and unfamiliar trials. Only chairs have labeled turns here. See [NiVe credits](vehicle-benchmark.md). Do not deploy these thresholds.

Reproduce from CameraLab with the earlier [ABO setup](quarter.md). Run opposite_pool.py under abo or fetch the pinned opposite.csv, then opposite_extract.py, opposite.py, center.py, reference.py and final_lock.py. Use final-eligible.csv under abo with all recorded images in their manifest paths. Execute final_pack.py and final_score.py separately. Exact hash checks require matching environment. For transfer_check.py use transfer-back.csv and original chair, sneaker and NiVe images.
