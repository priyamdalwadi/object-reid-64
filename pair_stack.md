# Rechecking corrected winners

[Retrieval and verification](https://arxiv.org/abs/2001.05027) motivate a two-stage test. Use [pair_quality](pair_quality.md) all96 and mine96 with secondary confidence. Fit the original [winner_quality](winner_quality.md) all33 and spread corrections on original winners with their original training scalers. Evaluate on the new winning pair, using its updated primary score and gap. Retain the corrected secondary offset exactly once. Add half or full residual in the same scoring convention as winner_quality. Primary is all96 with half spread. Both reviewers expect half to better handle correlated inputs. Training on original winners leaves a distribution shift.

Verify both zero controls, new winner mapping, raw and rank parity within each family. Report switched vs unchanged winners relative to original cyclic and paired outcomes vs each zero. Independently recalibrate both cutoffs. Same 64 bytes, measured +/-90, 387 development products, 22-record first and rolling, >=85% correct and both errors <1%. No fresh validation.

## Results

[Counts](pair-stack.csv), [threshold audit](pair-stack-audit.csv), [paired changes](pair-stack-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|all96_secondary|1228 / 23|58848|1530|6314|35|57245|
|all96_all33_0.5|1219 / 28|58574|1485|6314|59|57640|
|all96_all33_1|1208 / 24|57807|1385|6314|70|57464|
|all96_spread_0.5|1216 / 28|58486|1480|6314|59|57680|
|all96_spread_1|1213 / 26|58037|1281|4554|56|57413|
|mine96_secondary|1228 / 32|58576|1869|6116|28|57734|
|mine96_all33_0.5|1236 / 38|58994|1932|6116|22|57627|
|mine96_all33_1|1217 / 33|58064|1725|6116|39|57587|
|mine96_spread_0.5|1229 / 38|58780|1878|6116|22|57618|
|mine96_spread_1|1212 / 29|58047|1553|6116|39|57584|

Run pair_stack.py. Both controls, packed sizes, new winner checks, and within-family ranking and raw score checks passed. No unfamiliar accept occurred on a changed winner relative to cyclic. The primary all96 half spread gained 583 and lost 945 hits and prevented 182 while adding 132 unfamiliar accepts vs its own zero. Full spread on all96 gave 249 fewer net unfamiliar accepts with 811 fewer hits than its zero. This arm stayed above 85% pooled rolling recognition, but its 1281 unfamiliar accepts exceeded 916 allowed, and first galleries had 26 vs 16 allowed. All hindsight totals missed the target under fold budgets. These dependent development observations support checking confidence on stable but incorrect winners. They do not establish performance on new families.
