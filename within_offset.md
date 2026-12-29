# Does learning viewpoint variation transfer across products?

[Curran and Bauer](https://curran.web.unc.edu/wp-content/uploads/sites/6785/2015/03/CurranBauer2011.pdf) discuss separating within-subject and between-subject variation. Here split the squared loss for the two [cyclic](probe_gallery.md) query adjustments. For each training spin form weighted input and target means over its two or eight probes. Standardize aspect once as before. Fit a common slope to view deviations from spin means with weight a and to spin means minus training means with weight 2-a. Preserve row weights, spin mass and ridge .1. Test a = 1 (control), 0, .5, 1.5 (primary all96), 2. Always anchor the intercept at the original weighted target mean. Equal weights must reproduce the original solution. Opposite training halves also supplied centroid references.

Both reviewers expect moderate within emphasis to help difficult views. Freeze [pair_stack](pair_stack.md) all96 and mine96 spread 1 corrected ranking and verifier weights trained with the original offsets. Change the query maps at inference before computing verifier inputs, with no spin IDs or other views at inference. Jointly recalibrate both gates. Verify unchanged ranking, gap, 64-byte records, and both controls. Report paired errors by start and fold, training loss components, first and rolling. Same +/-90, >=85% correct, both errors <1%, 387 reused development products. The frozen verifier can react to score shifts. No fresh validation or causal memorization test.

## Results

[Counts](within-offset.csv), [threshold audit](within-offset-audit.csv), [paired changes](within-offset-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|all96_spread_1|1213 / 26|58037|1281|4554|56|57413|
|mine96_spread_1|1212 / 29|58047|1553|6116|39|57584|
|all96_w0|1216 / 25|58333|1678|7920|70|57070|
|mine96_w0|1221 / 29|58293|1818|6820|39|56629|
|all96_w0.5|1226 / 29|58459|1559|5852|70|57590|
|mine96_w0.5|1219 / 28|58376|1656|6358|39|57376|
|all96_w1.5|1204 / 25|57955|1313|4180|73|57235|
|mine96_w1.5|1204 / 29|57929|1527|6138|42|57424|
|all96_w2|1072 / 28|49982|1243|3982|14|46781|
|mine96_w2|1064 / 24|49932|1040|2882|14|47406|

Run within_offset.py. [Training RMSE components](within-offset-loss.csv). Weight 1 reproduced the original solutions and both control tables. The primary all96_w1.5 gained 468 hits and lost 550 while adding 122 unfamiliar accepts and preventing 90. View-only training reduced within-product fitting errors but all96_w2 lost 8055 net hits. Product-only training gained 296 net hits but added 397 net unfamiliar accepts. Neither endpoint nor moderate changes solved rejection. Even the highest hindsight count was 306 short under fold budgets. Retain the balanced control.
