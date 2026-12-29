# Training against the nearest false winner

[Open-set identification](https://arxiv.org/abs/1705.01567) motivates separating rejection of unknowns from verification. Two agents reviewed before training. Use dual_gate scaled_score as the fixed 64-byte control after the band path experiment. Freeze its primary ranking and raw threshold. Train a logistic secondary with half the signed primary lead as a fixed offset outside standardization. Each training query contributes its true match against the strongest rival and a simulated unknown winner after removing the true match, using the next rival as runner-up.

Compare 15 scaled features and 30 scaled + primary features, each on original training only or an equal mix of original and opposite development half. Original six panels of 40 at zero, opposite full same-category panels at four starts. Equal object weights within source, total 480 across balanced rows, original pair scaler, unit L2 excluding intercept. Refit confidence gate above all unfamiliar calibration winners on original six calibration panels. Same evaluation as band_path including both folds and first and rolling galleries. No held-out transfer data. Training uses in-sample primary predictions and larger galleries than deployment. The blended 15 is primary. Reviewers predict fewer hard mistakes but warn of shifted margins and correlated inputs. Require exact control, ranking and raw error parity. Same 85% accepted at measured +/-90 and both false rates below 1%.

## Results

Control rows and thresholds reproduced. All variants ranked 66857/68112 correct first, accepted zero wrong known, and passed 17908/3447136 raw false pairs. First galleries ranked 1372/1408 with 415/66704 false pairs. [Full counts](rival-offset.csv).

|Training|First correct /1408|First unfamiliar /1688|Rolling correct /68112|Unfamiliar folds /46632 and /45040|
|---|---:|---:|---:|---:|
|Global|1027|19|48359|518 + 360|
|Original 15|972|17|45601|381 + 272|
|Blend 15|944|19|44755|418 + 353|
|Original 30|934|12|43676|288 + 245|
|Blend 30|870|15|41611|321 + 210|

The prespecified blend gained 307 hits and saved 100 unfamiliar accepts in fold 0 but lost 3911 hits for seven saves in fold 1. Pooled recognition fell to 65.71%. Every refit rejected more genuine objects on balance. This comparison uses separately calibrated operating points and does not establish a worse curve at every threshold. No promotion or independent test. Repeated galleries share queries. Next investigate evidence beyond the candidate pair and single nearest rival, such as the distribution of matches to the remaining gallery.
