# Nonlinear estimates of query difficulty

[Kernel ridge regression](https://scikit-learn.org/stable/modules/kernel_ridge.html) allows nonlinear offsets without changing the fingerprint. Both reviewers approved and favor a wider kernel. Follow [within_offset](within_offset.md) controls, freezing both pair and spread models, same cyclic training inputs and targets, source weighting and ridge .1. Keep standardized aspect linear. Compare unit dual neural dot product to Gaussian exp((dot-1)/tau), or their sum, at tau 1 (primary all96 sum) and .25. Also scale the sum to the training-weighted centered trace of the original neural component. Center every kernel with training weights only and check the linear dual against original coefficients.

Check rank, gap, bytes, calibrated and hindsight gates, trace, fit error, memory and prediction cost. Kernels can be expensive and narrow neighborhoods may overfit. Shared references are training products only. No evaluation gallery items added to the kernel. Same 387 development products, 64 bytes per enrollment, measured +/-90, first and rolling 22-entry galleries, >=85% accepted and <1% both errors. No new validation.

## Results

[Counts](offset-kernel.csv), [threshold audit](offset-kernel-audit.csv), [paired changes](offset-kernel-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|all96_spread_1|1213 / 26|58037|1281|4554|56|57413|
|mine96_spread_1|1212 / 29|58047|1553|6116|39|57584|
|all96_rbf1|1231 / 25|58658|1389|4840|73|57001|
|mine96_rbf1|1225 / 23|58261|1271|3410|39|57340|
|all96_sum1|1222 / 31|58343|1607|5544|73|57244|
|mine96_sum1|1218 / 30|58386|1725|5962|42|57703|
|all96_matched1|1221 / 26|58378|1444|5654|70|57175|
|mine96_matched1|1211 / 27|58007|1586|5852|39|57647|
|all96_rbf0.25|1237 / 34|58828|1834|6996|104|56597|
|mine96_rbf0.25|1224 / 22|58264|1231|3388|46|57445|
|all96_sum0.25|1232 / 27|59030|1597|4840|87|56900|
|mine96_sum0.25|1234 / 36|58659|1930|5808|46|57616|
|all96_matched0.25|1231 / 29|58835|1609|5126|77|57179|
|mine96_matched0.25|1222 / 24|58237|1233|3388|39|57506|

Run offset_kernel.py from CameraLab. [Fit diagnostics](offset-kernel-loss.csv) show lower training errors but the primary adds 306 hits and 326 unfamiliar accepts. No arm passes rolling gates even in hindsight (best 57703 vs 57896 required). The nonlinear predictor arrays occupy 25.15-25.45 MB shared per fold excluding scalars and training workspace. Median warm single-probe prediction about 0.54-0.59 ms on this host, excluding feature extraction. Keep the linear baseline.
