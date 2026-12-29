# Interactions between appearance cues

[Lin et al.](https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Lin_Bilinear_CNN_Models_ICCV_2015_paper.html) used outer products of local activations for fine-grained recognition. Here we instead multiply pairs of already computed similarity cues to learn whether agreements reinforce each other.

Both reviewers approved for development and predict stronger regularization will help. Freeze [pair_stack](pair_stack.md) training splits, weights, mining, ridge offsets, original verifier, gates procedure and enrollment. Add to each 96-term scorer either 465 unique products including squares of tanh train-standardized first 30 fields divided by sqrt(30) (primary all96 with spread), unscaled products or 30 squares only. Unscaled interactions risk overfitting. Compare uniform and mined training, secondary alone and frozen spread after reranking, zero coefficient parity, norms, score variation and paired errors by changed winner. Same 387 development spins, measured +/-90, 22-entry first and rolling galleries. Require >=85% correct accepts, both errors <1%, 64 bytes. No independent validation.

## Results

[Counts](cue-products.csv), [threshold audit](cue-products-audit.csv), [paired changes](cue-products-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|all96_secondary|1228 / 23|58848|1530|6314|35|57245|
|all96_spread_1|1213 / 26|58037|1281|4554|56|57413|
|all96_scaled_secondary|1228 / 23|58752|1504|5830|35|57215|
|all96_scaled_spread_1|1213 / 21|58100|1212|4576|70|57506|
|all96_full_secondary|1241 / 34|59279|1915|3916|61|57527|
|all96_full_spread_1|1221 / 24|58753|1534|5456|84|57647|
|all96_square_secondary|1228 / 23|58684|1526|6204|35|57205|
|all96_square_spread_1|1214 / 25|58081|1295|4642|56|57355|
|mine96_secondary|1228 / 32|58576|1869|6116|28|57734|
|mine96_spread_1|1212 / 29|58047|1553|6116|39|57584|
|mine96_scaled_secondary|1236 / 33|59051|1872|5764|28|57605|
|mine96_scaled_spread_1|1206 / 25|58101|1529|5764|70|57578|
|mine96_full_secondary|1245 / 27|59462|1737|5896|28|57023|
|mine96_full_spread_1|1220 / 23|58687|1543|3806|67|56932|
|mine96_square_secondary|1234 / 35|59114|1922|6248|28|57636|
|mine96_square_spread_1|1216 / 26|58315|1601|6248|39|57581|

Run cue_products.py from CameraLab. [Training diagnostics](cue-products-fit.csv). Primary gained 63 net hits and cut 69 unfamiliar accepts, with 22 more false pairs. All these gains in accepted recognition and rejection occurred with unchanged winners. Rolling recognition 85.30%, unfamiliar accepts 1.32% (296 too many), false pairs 0.133%. First unfamiliar accepts 21/1688 also fail. No variant reaches the rolling target even with separate hindsight gates under both fold budgets. These are repeated searches on 387 development products, not independent samples.
