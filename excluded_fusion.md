# Learning rejection from cross-category calibration scores

Both agents reviewed. Inspired by [logistic score fusion](https://publications.idiap.ch/attachments/papers/2016/Ferras_INTERSPEECH_2016.pdf), use the same [excluded scores](excluded_odds.md) with a fixed primary threshold immediately above the first forbidden nonmate (floor of 0.1% of 1647360 allowed, whole ties). Compare unchanged confidence to standardized logistic C=1 with two fields (raw leader and confidence) or eight (add gap, leader minus log-mean-exp of 21 others, runner-up, rival mean and population SD, leader minus rival mean divided by SD floored at 1e-6). Gap is redundant with runner and leader, which changes L2 regularization. Keep rank fixed.

Fit on all calibration searches, labeling correct leaders positive and all others negative. Each spin has unit mass split equally between available classes and uniformly within each class. Fit weighted scaling and regression excluding all chairs together, or table, sofa or lamp. Use out-of-category predictions to set confidence strictly above the third highest eligible spin peak among unfamiliar searches. Accept all eligible scores if fewer than three spins survive. Refit on all 240 calibration spins and transfer cutoff unchanged. Report drift on calibration scores, actual paired changes and per-type errors. No decision selection on evaluation labels. Same first and rolling 64-byte 90-degree development objectives. This examines confidence alone. A restrictive raw cutoff can preclude success.

## Results

Run excluded_fusion.py after excluded_odds.py. [Paired counts](excluded-fusion.csv) and [calibration score drift](excluded-fusion-audit.csv). The fixed raw gate passed 31306/3447136 wrong pairs and retained 61946/68112 correct leaders across all arms. First galleries had 614/66704 wrong pairs.

|Fields|First correct /1408|First unfamiliar /1688|Rolling correct /68112|Rolling unfamiliar /91672|Wrong known|
|---|---:|---:|---:|---:|---:|
|Original confidence|942|12|46195|823|14|
|Two|1167|37|55429|2324|120|
|Eight|1126|31|52874|1925|87|

Original confidence with the fixed raw allowance meets both pooled error limits but rejects too many genuine matches. Neither learned rule passes. Mean distinct unfamiliar calibration spins accepted per fit rose from two to 3.0 and 2.875 respectively after refitting. These are repeated searches on development products. No independent images scored.
