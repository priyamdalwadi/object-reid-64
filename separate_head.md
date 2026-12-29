# Does the verifier rely too much on features learned on the same products?

Both agents approved a development diagnostic. [Stacked generalization](https://scikit-learn.org/stable/modules/ensemble.html#stacked-generalization) motivates using outputs on objects excluded from neural fitting for the second learner. This is a fixed role change. Expect lower DINO slopes and fewer false pairs after separating identities, particularly after missing-mate training.

Keep the four [open block](open_block.md) cached representations, projections, means computed on neural training views, 64-byte gallery packing and 240 calibration IDs unchanged. Verify original counts on the 387 extra products across all starts. For each representation compare original smooth verifier fitting (first 40 spins per panel) with a separate verifier fit (positions 80 through 119, zero-based, same published family order). Set aside the last two per panel. The former original evaluation panels are development data only and receive no evaluation scores here. Check transitive family disjointness across roles. The two 240-product pools can differ in family diversity and difficulty, so compare the same change under frozen DINO.

Refit the pair scaler, smooth weights and both numeric gates per arm, using the existing 823 calibration nonmate allowance and confidence above every unfamiliar leader. Report standardized and raw slopes with adjusted intercept, mate minus strongest of 39 other same-panel products on both fitting pools, and paired changes on identical extra development galleries. Keep first and rolling counts, both +/-90 directions and the same 85% recognition and strict 1% error limits. No independent data.

## Findings

Run [separate_head.py](separate_head.py) after open_block from CameraLab. All archived extra-category decisions reproduced at count level. The three original pools (neural training, calibration, separate verifier) span 192, 239 and 239 distinct families respectively, disjoint from each other and all 387 extra products. [Fit parameters](separate-fit.csv), [score margins](separate-margin.csv) and [decisions](separate-head.csv). Raw columns 0 and 1 are the DINO and SigLIP slopes per score unit and 15 is the adjusted intercept.

| DINO representation | Verifier pool | DINO slope | Correct /68112 | Unfamiliar /251432 | False pairs /6961856 |
|---|---|---:|---:|---:|---:|
| Frozen | Same |2.61|41023|2102|40106|
| Frozen | Separate |5.44|45961|3548|62832|
| Closed ranking | Same |16.95|37645|1438|89540|
| Closed ranking | Separate |10.69|40651|1854|97350|
| Missing mate float | Same |14.75|41687|2611|173690|
| Missing mate float | Separate |8.82|43110|2516|123442|
| Missing mate sign | Same |17.20|39795|2312|240746|
| Missing mate sign | Separate |8.73|44632|3153|137522|

All adapted models had lower mean DINO margins on separate products and lower DINO slopes after changing pools. Sign training gained 5245 hits and lost 408 while adding 841 unfamiliar accepts net. Its false pairs dropped by 103224 but still exceeded budget. Closed training instead increased false pairs. Frozen DINO gained 4938 hits without any neural training, so family composition and sample difficulty could explain part of the change.

Every separate arm exceeded at least one error budget. First galleries also failed, with 29 to 55 unfamiliar accepts per 2392 searches. Neither this split nor its repeated galleries provide independent validation. Test whether related products treated as negatives influence the fitted verifier before attributing the effect to neural overfitting.
