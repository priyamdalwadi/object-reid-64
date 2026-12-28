# Does front/back variation predict quarter-turn appearance?

Two reviewers approved this physical development study. Building on [quality-aware scoring](https://openaccess.thecvf.com/content/WACV2023/papers/Terhorst_QMagFace_Simple_and_Accurate_Quality-Aware_Face_Recognition_WACV_2023_paper.pdf) and the [earlier catalog study](uncertainty.md), test whether a learned correction can anticipate how much color and texture will change.

Freeze [four-view discriminant and 5% negative loss](tail_risk.md). Reproduce 96 patch signs. Keep the literal first 48 enrollment signs and normalize the continuous query prefix to unit length. Compare six zero bytes against six bytes storing variation. Compute one plus nearest-even rounded mean absolute front/back code difference over the two retained quantiles per channel. Zero indicates missing. Keep the 64-byte layout, invalid masks and both query signs. Verify padded and unadjusted variation arms give identical scores.

For each channel let d be the mean absolute difference between query and decoded enrollment quantiles, and s the decoded variation. Compare log1p(d), log1p(max(0,d-0.5s)), log1p(d)-0.5 log1p(s), and log1p(d) minus predicted genuine log distance. Retain signed residuals. Fit six-output ridge using standardized log1p spreads (unit scale for constants), mean squared loss plus 0.2 times squared coefficient norm and unpenalized intercept. Use eligible genuine directions averaged per usable training identity, equal identity weight, only the other 96 IDs for each held training group then 128 for calibration and test. Missing records remain ineligible. Require at least one eligible training identity. No test adaptation.

Refit the usual scorer and first-gallery gates per arm. Report paired counts, clipping, score drift and unknown errors. High variation may overcredit impostors. Opposing views may both hide the same side detail. No new validation.

## Development results

Run [spread.py](spread.py) after the patch and physical studies. [Panel counts](spread.csv), [coverage](spread-coverage.csv), [score distributions](spread-drift.csv). The control reproduced. The padded and unused spread records gave identical evaluation scores and gates.

| Local signs and adjustment | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | Accepted wrong known |
|---|---:|---:|---:|---:|---:|---:|
| 96 |104|9|13581|825|4092|19|
| 48 padded |104|8|13492|845|4620|19|
| 48 raw |104|8|13492|845|4620|19|
| 48 half |91|14|12285|958|4092|43|
| 48 log |93|15|12210|913|3806|43|
| 48 ridge |92|12|12220|957|4312|43|

The half subtraction clipped 32606 of 697236 usable channel comparisons across the full evaluation matrices. Three enrollments were unusable. Each correction increased wrong known acceptances from 19 to 43. Ridge reduced raw rejections of correct leaders from 3027 to 2694 but increased confidence rejections from 1486 to 2959. No correction improved recognition.

## Follow-up on robust distance mappings

Both reviewers approved an alternative inspired by [robust losses](https://openaccess.thecvf.com/content_CVPR_2019/papers/Barron_A_General_and_Adaptive_Robust_Loss_Function_CVPR_2019_paper.pdf). Keep the original 96 patch signs and the four-view discriminant 5% negative objective. Retain the original log1p control. Recover the pre-log distance d with expm1. Appearance channels are in byte-code units and geometry is already multiplied by 255. For each channel set s to the larger of one and the weighted 75th percentile of eligible genuine distances in the four held training groups. Use the first sorted value reaching 75% cumulative mass using existing balanced weights. Compare d/(d+s), 1-exp(-d/s) and log1p(d/s) across all nine distances. Also try each bounded mapping on the six appearance channels alone. Preserve other inputs and refit scaler, scorer and gates identically. Report scale floors, saturation at 0.99 for bounded transforms, ties and errors. Bounded distances can reduce the influence of outliers but may discard useful negative evidence.

### Mapping results

Run [robust.py](robust.py) after the invariant and high-loss studies. [Results](robust.csv) and [channel diagnostics](robust-scales.csv). The 96-sign control reproduced. No scale needed flooring across the 27 panel-channel combinations. There were no eligible winner ties. The exponential mapping reached 0.99 for 260504 of 1045854 eligible full-matrix distances, or 144320 of 697236 when restricted to appearance. Neither ratio arm reached 0.99.

| Mapping | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | First rank /18480 |
|---|---:|---:|---:|---:|---:|---:|
| Original |104|9|13581|825|4092|17980|
| Ratio |100|6|13260|713|3410|17957|
| Exponential |97|5|12957|593|3586|17896|
| Scaled log |104|9|13653|881|4114|18004|
| Appearance ratio |101|9|13379|743|3872|17995|
| Appearance exponential |98|8|13147|735|3476|17965|

Scaled log gained 72 correct acceptances and eliminated the 19 accepted wrong known decisions. However, unfamiliar accepts increased by 56 and panel zero reached 413/33040. On panel one 1445 correct leaders failed the raw floor and another 629 failed confidence. All bounded mappings lost correct matches. The scaled log result remains 2055 hits short on correlated shifts, and first galleries missed both recognition and unfamiliar targets.
