# Correct each comparison before choosing a winner

[Pair-dependent representations](https://openaccess.thecvf.com/content_cvpr_2016/papers/Wang_Joint_Learning_of_CVPR_2016_paper.pdf) motivate conditioning on both images. Move [quality-dependent verification](winner_quality.md) upstream of ranking. Both reviewers approved. They expect training on close competitors to risk worse ordinary pair calibration.

Use the existing [cyclic](probe_gallery.md) group-deleted training query shifts from cross_gate. Keep the base primary score minus its shift as a logistic offset. Learn an additive pair correction using both 15-column comparisons, log aspect and log1p winner_quality disagreement of each candidate. Compare those 32 inputs alone or also their products with tanh of each of the two standardized quality inputs. Fit standardization on balanced training pairs, no rescaling of products. Use the winner_residual penalty and free intercept. The comparisons can change the effective slope.

Each query contributes equally within source. Assign half to the mate. Other half to all within-panel nonmates uniformly, or to the strongest original primary nonmate in each absent 22-entry gallery, averaging over absent shifts per query. Equal total source weights of 126. Freeze mining before updates. Recompute rankings, reject ties and use the new gap. Confidence is original secondary at the new winner minus its query shift plus half the new gap, or updated top raw plus half the gap. Primary is mined with interactions and original secondary. Recalibrate jointly per arm. Verify zero correction replay, exact pair counts, winner changes, gradients, 64-byte parity, first and rolling. Same >=85% at measured +/-90, <1% both errors, 387 reused development products only.

## Results

[Counts](pair-quality.csv), [threshold audit](pair-quality-audit.csv), [paired changes](pair-quality-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|cyclic|1208 / 19|58224|1627|6666|46|55455|
|all32_secondary|1218 / 25|58544|1645|5874|35|56765|
|all32_raw|1182 / 29|56824|1505|4840|48|56727|
|all96_secondary|1228 / 23|58848|1530|6314|35|57245|
|all96_raw|1189 / 24|57165|1369|4554|48|57382|
|mine32_secondary|1224 / 37|58453|1685|4598|28|56514|
|mine32_raw|1207 / 30|57743|1646|4950|48|55867|
|mine96_secondary|1228 / 32|58576|1869|6116|28|57734|
|mine96_raw|1195 / 31|57140|1564|5016|31|57168|

Run pair_quality.py. [Training](pair-quality-fit.csv). All control and gradient checks passed. The two folds gave 97960 and 100056 negative comparison rows, or 6569 and 6917 after mining and combining repeated exposures. Primary mine96 changed 20215 of 159784 winners, gained 1500 and lost 1148 hits but added 674 and prevented 432 unfamiliar accepts. All96 changed 14276 winners. Its secondary version gained 1120 and lost 496 hits and prevented 312 while adding 215 unfamiliar accepts. Thus both rolling metrics improved but first-gallery unfamiliar accepts rose by four. The highest hindsight count remained 162 short under fold budgets. No pass.
