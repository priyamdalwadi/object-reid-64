# Refit verification after candidate scoring

[Stacked generalization](https://www.sciencedirect.com/science/article/pii/S0893608005800231) motivates training on the outputs of an earlier scorer. Both reviewers approved a partial cross-fit diagnostic. Keep [pair_stack](pair_stack.md) all96 and mine96 fixed. Replay the previous secondary and full-strength spread controls. Rebuild winners, gaps, features, correctness labels and verifier scaling for the fitting products with these new rankings. Train spread at full strength with original shifts or refit the cyclic query ridge using unshifted new primary scores, original secondary scores and new gaps. Include the latter without verification. Primary all96 with refitted shifts and spread.

Use original group deletion for fitting query corrections, training-only scalers, joint calibration and separate evaluation. The primary pair scorer has still seen verifier training examples, so in-sample optimism is possible, particularly with mined rivals. Verify unchanged ranking and gaps under offsets, new shifts applied once, 64-byte records, both control replays and paired changes by switched winner. Same 387 development products, measured +/-90, first and rolling 22-entry galleries, >=85% correct accepted and <1% each unfamiliar and pair errors. No independent validation.

## Results

[Counts](pair-retrain.csv), [threshold audit](pair-retrain-audit.csv), [paired changes](pair-retrain-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|all96_secondary|1228 / 23|58848|1530|6314|35|57245|
|all96_spread_1|1213 / 26|58037|1281|4554|56|57413|
|all96_verifier|1215 / 26|58334|1432|6314|70|57462|
|all96_offset|1212 / 29|58375|1520|3344|54|57027|
|all96_both|1219 / 22|58609|1418|5522|73|56779|
|mine96_secondary|1228 / 32|58576|1869|6116|28|57734|
|mine96_spread_1|1212 / 29|58047|1553|6116|39|57584|
|mine96_verifier|1212 / 26|58027|1534|6116|53|57679|
|mine96_offset|1203 / 40|57824|1729|3652|42|57286|
|mine96_both|1224 / 37|58552|1804|3982|53|57046|

Run pair_retrain.py. All four control replays passed, with unchanged enrollment, winner order and gaps under the query offsets. Secondary and spread_1 are prior controls, verifier retrains the final rule with original shifts, offset refits shifts alone and both retrains both stages. The primary all96_both gained 731 hits and lost 159 against all96_spread_1, adding 255 unfamiliar accepts and preventing 118. Relative to all96_secondary the respective counts were 1252, 1491, 288 and 400. Only 16 hits and zero unfamiliar accepts in the primary arm had switched winners relative to cyclic. No variant accepted an unfamiliar search on a switched winner. None passed the pooled point targets. The overlap in training roles limits causal interpretation.
