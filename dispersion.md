# Eight bytes for foreground color variation

Two reviewers approved this development test. [Region covariance](https://merl.com/publications/docs/TR2005-111.pdf) motivates measuring color variation along several axes. Pillow fronts and backs can differ, so opposing-view averaging might obscure the pattern. Keep all ten [assisted full](kiss_metric.md) panels, roles, four starts on extra panels and one on original, smooth refits and gates (823 pair passes maximum on calibration, confidence strictly above every absent winner). No holdout. Require >=85% accepted correct at +/-90 degrees, both error rates below 1%, 64 bytes.

Compare assisted full and [padded](octave.md) 192 DINO bits, then replace eight padding bytes with one of two joint color summaries. Use the standard eroded quarter crop and OpenCV byte Lab or 50 times log(RGB+10) in the orthonormal basis (1,1,1), (1,-1,0), (1,1,-2) normalized by row. In either space take population SD along unit directions L, a, b, a+b, a-b, L+a, L+b and L-a-b. Code as nearest even round of 48 log(1+SD), clipped to 0..254 plus one, zero for fewer than eight pixels. Average valid codes across opposing views, one valid suffices, zero for neither. Compare with log(1+absolute code difference) per axis, log(17) if missing. Check clipping, missingness, byte parity and control decisions. Report first and rolling outcomes, eligibility and exploratory pillow counts by orientation. No angle or image metadata in scoring.

## Findings

[Code](dispersion.py), [per-start counts](dispersion.csv), [support audit](dispersion-support.csv). All 6024 views supported both codes without clipping. The full control reproduced exactly. No wrong known accepts occurred.

|Arm|Original correct /11088|Extra first correct /704|First unknown /2392|Extra rolling correct /68112|Rank one|Raw eligible|Unknown /251432|False pairs /6961856|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Full|9291|475|17|39032|66046|56289|1600|33286|
|Pad|9241|471|18|38855|65970|56394|1607|35310|
|Lab|5493|358|1|27465|64682|55540|815|35904|
|Log RGB|9202|474|35|40892|64804|54759|2195|29744|

Pillow entries below are correct accepted / correctly ranked and passing the pair threshold, each out of 5324 known searches. Starts indicate the enrollment direction. Each query is a quarter turn away.

|Arm|0|45|90|135|
|---|---:|---:|---:|---:|
|Full|1083 / 3982|956 / 2862|1024 / 2620|898 / 2615|
|Pad|1062 / 3982|913 / 2864|1012 / 2613|903 / 2604|
|Lab|511 / 3076|443 / 2911|462 / 2544|457 / 2824|
|Log RGB|1219 / 2946|1034 / 2771|1115 / 2547|1084 / 2591|

Full ranked the true pillow first 19421/21296 times, admitted 12079 through the pair gate and accepted 3961. Log RGB raised accepts to 4452 while reducing first ranks to 18431 and eligible hits to 10855. Its unfamiliar pillow accepts rose from 177 to 505. Across all extra products, log RGB gained 3514 hits and lost 1654 but exceeded the unfamiliar limit in first galleries (35/2392). Neither new descriptor improved rank or raw eligibility. These shifts reuse products and photos. Keep the control and do not spend fresh validation data on this variant.
