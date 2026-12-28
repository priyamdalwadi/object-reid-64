# Gallery sensitivity

Two agents approved this development diagnostic. Reuse the ten old ABO pools and the [original role-specific](roles.py) training folds, head and raw plus half-gap thresholds. Keep 12 setup identities per pool unchanged. Rotate only the evaluation galleries. No selection among shifts. Verify the original shift against published counts. Fill absent-view caches from the existing manifests only. Include every nonreference identity once as a starting point, taking the next 22 including the start cyclically in manifest order. Use both individual side queries for enrolled identities, one alternating sign by original index for all others. Assert 22 enrollments per ID and 64 serialized bytes each. No side query available when packing.

Report correct accepted, unknown accepts, individual wrong pair thresholds, pass frequency, ranges and quantiles, per-ID misses and distinct false attractions. Expect highly correlated outcomes because adjacent galleries share 21 entries. Report pooled rates and equal-panel and equal-category means, no independent validation or population inference. No use of unseen turntable images.

[Shift counts](rotation.csv), [summaries](rotation-summary.csv), [object counts](rotation-ids.csv), [false attractions](rotation-pairs.csv). Every shift zero count reproduced. All 897 newly encoded views were processed without fallback and all 2481 additional profiles were valid. The 1047 shifts yielded 33205/46068 correct (72.08%), 707/89509 unfamiliar accepts (0.79%) and 7638/2936626 wrong pairs (0.26%). Only 139 shifts met all three goals. Equal-panel means were 73.70%, 1.11%, 0.34%. Equal-category means were 71.59%, 1.36%, 0.39%. Counting every shift gives large panels more weight.

Of 1047 objects, 186 were never accepted correctly in any of their 44 known trials and 649 were always accepted correctly. Across the correlated trials there were 430 ranking errors, 5393 misses at the raw threshold and 7040 more rejected by confidence. The 707 false accepts involved 59 directed pairs and 53 distinct enrolled targets. The original selection was not representative. No method change. Run rotate_extract.py then rotation.py from CameraLab after the earlier catalog experiments.

## False-attraction metadata audit

Two reviewers approved this descriptive check. No case removal, new scoring or retuning. Join all available ABO listings per spin. Match nonempty normalized exact brand, color, model, explicit parent if available, item ID, 3D model ID and linked product images. Normalize with NFKC, case folding and whitespace collapse. Ignore nulls. Select one deterministic English title per spin, preferring en_US then lexicographic order. Compare sets of alphanumeric tokens by Jaccard similarity with and without brand words and category name. Also report overlap with numbers removed to highlight variants. An empty set is missing. Compare each affected source with its eligible same-panel candidates, separately using distinct directed pairs and weighting by the number of shifts in which the source is absent and the target enrolled. Also compare each false event with its 21 alternative enrolled candidates in that same gallery. Keep repeated exposure distinct from unique pair evidence. Report coverage separately. Catalog resemblance is not proof of physical identity.

[Audit](catalog-audit.csv) and [directed pairs](catalog-pairs.csv) from [ABO](abo.md). Of 59 distinct directed errors, 55 shared a brand, 43/58 shared a recorded color, none shared a linked image or item ID, and 0/54 shared a 3D model ID. Parent links were missing. Brand overlap was 22.9% among 4976 eligible directed alternatives from affected sources. Across 707 repeated events, 91.8% of winners shared a brand vs 20.7% of the 14847 other gallery entries. This motivates testing metadata in training only.

## Training on similar products

[Block-SCL](https://arxiv.org/abs/2207.02008) uses candidate blocking for product matching. Here we test a related idea in a visual verifier. Two agents reviewed this retrospective experiment before fitting. Use all directed nonreference pairs once per sign, three arms. Uniform negatives, triple weight on same brand, or fivefold only for same brand plus matching color or cleaned title Jaccard >= 0.5. No stacking. Use audit preprocessing, dropping brand and category tokens, numeric tokens including mixed digits, common sizes and the stop list in the script. Missing fields never match. Preserve equal class, direction, identity, panel within category and category mass by normalizing per probe. Same six channels, logistic mass 24 and image-only inference in every arm. No metadata in packing, gate fitting or matching.

Exclude outer test category from all fitting. For each other category generate calibration scores excluding it too. Give categories equal weight, panels within categories equal weight and exposures within each panel equal weight over all cyclic shifts. Use the strict 0.2% wrong-pair and 1% unfamiliar top plus half gap cutoffs independently, excluding the crossing tie. Apply unchanged to original and all shifts. Report counts, macro rates, passes and same-brand false outcomes against exposure. Prediction is reduced same-brand errors at risk of lower recognition. This reuses inspected development identities.

[Training code](brand.py), [counts](brand-summary.csv), [shift replay](brand-shifts.csv). Run brand.py from CameraLab with the rotation caches and ABO listings.

| Negative weights | First correct /440 | First unknown /827 | All correct /46068 | Unknown /89509 | Wrong pairs /2936626 | Passing shifts /1047 |
|---|---:|---:|---:|---:|---:|---:|
| Uniform |306|4|29864|531|3469|92|
| Brand |305|4|29775|529|3469|86|
| Close |304|5|29875|534|3473|85|

All original arms had 25/27434 wrong pairs. Equal-category all-shift rates (correct, unfamiliar, wrong pairs) were 65.36%, 1.159%, 0.208% for uniform, 65.29%, 1.157%, 0.208% for brand and 65.34%, 1.155%, 0.206% for close. Of 504514 same-brand unfamiliar candidate exposures, 485, 483 and 488 won and passed respectively. Of 1464684 remaining exposures, 46 did so in every arm. Uniform ranking was correct 45682/46068 times but 15818 of these correct winners were rejected. Neither training change justifies adoption. The control changed the training population and calibration relative to the earlier rotation study, so comparisons isolating metadata must stay within this table.

## Gallery context

[Open-Set Biometrics](https://www.cvlab.cse.msu.edu/pdfs/Su_Kim_Liu_Jain_Liu_OpenSet.pdf) motivates separating identification from rejection. Two reviewers approved a retrospective comparison of top plus half gap, logistic confidence on top, gap and winning six channels, and that head plus context. Context uses mean and population SD of 21 rival logits (SD floor 1e-6) and maximum and mean 384-bit agreement of the winner with the 21 other records in the current gallery. No persistent context or extra per-object fields. Same uniform pair model. Calibration on all wrong exposures at strict 0.8% and separately on all unfamiliar confidence scores at strict 0.9% using the weighted rule above. No reassignment, reject ties.

For outer category A and inner calibration category B, train winner head from remaining categories C with pair models excluding A,B,C. Score B with pair model excluding A,B. For final fit omit B from these exclusions. Fit-only standardization and L2 logistic mass 24 at each stage. Balance categories then panels, half weight known and half absent, uniform within role and shift. Label wrong known winners negative. Expect context to help when the enrolled gallery contains near duplicates, with risk of overfitting category density. Report original and all correlated shifts.

[Code](context_gate.py), [summary](context-summary.csv), [paired shift rows](context-shifts.csv). Run context_gate.py from CameraLab with rotation caches. All 1047 shifts matched across arms on raw cutoff, denominators, rank, raw errors and raw correct. Raw pair errors were 127/27434 initially and 18167/2936626 across shifts.

| Confidence | First correct /440 | First unfamiliar /827 | All correct /46068 | All unfamiliar /89509 | Passes /1047 |
|---|---:|---:|---:|---:|---:|
| Top plus half gap |297|4|28730|430|98|
| Learned winner |300|5|29305|427|100|
| With context |292|5|28326|428|94|

Equal-category all-shift rates were respectively 63.49%, 0.996%, 0.790% for the fixed gate, 64.42%, 1.007%, 0.790% for learned and 62.16%, 0.878%, 0.790% with context. Adding context lost 979 accepted hits and added one unfamiliar error. The raw floor retained 42103 correct winners but does not enforce the unfamiliar budget by itself. Learned winner rejected another 12798 of these. No arm qualifies. Different pair and unfamiliar calibration budgets preclude attributing differences from the brand study to training alone. The original rotation baseline still has higher pooled recognition. No independent holdout used.
