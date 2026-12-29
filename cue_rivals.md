# Checking each field against its strongest rival

[Score and rank fusion](https://biometrics.cse.msu.edu/Publications/Multibiometrics/JainNandakumarRoss_ScoreNormalization_PR05.pdf) motivates a test after the [false acceptance audit](rival_errors.md). Both reviewers favor ranks but these lose close margin size. Keep top1 deltas and append 26 fields: winner minus best of 21 other entries separately for each neural cosine, and reverse signs for 24 Lab and edge errors. Alternative is fraction beaten with half credit for ties. Use valid jointly supported band statistics as before, require nonempty support. Count distinct strongest rivals per search with stable tie order by primary rank.

Refit the training-only verifier, check zero added slopes and reproduce both top1 controls. Zero-start usual calibration and four-start strict (primary margin with 17/34560 allowance), no threshold transfer from evaluation. Compare switched and unchanged winners to their corresponding controls. Same 387 development products, +/-90, first and rolling, 64 bytes, >=85% correct and both errors <1%. No independent claims.

## Results

[Counts](cue-rivals.csv), [threshold audit](cue-rivals-audit.csv), [paired changes](cue-rivals-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|top1|1235 / 22|59163|1426|4576|84|58314|
|top1_2000|1196 / 13|57373|1047|4642|84|58314|
|margin|1239 / 23|59383|1501|4576|84|58283|
|margin_2000|1213 / 13|58320|1210|3872|84|58283|
|rank|1238 / 22|59368|1517|4576|90|58375|
|rank_2000|1193 / 13|57214|947|4180|70|58375|

Run cue_rivals.py from CameraLab after rival_angles. [Fits](cue-rivals-fit.csv). Both controls reproduced. Average distinct rivals 1122901/159784 = 7.03. Primary margin_2000 improves first pooled results to 1213/1408, 13/1688 and 82/66704, passing pooled first only (fold 0 alone has 9/856 unfamiliar accepts). Rolling 58320/68112, 1210/91672 and 3872/3447136. Fold 0 has 825/46632 unfamiliar accepts versus 385/45040 in fold 1. Primary adds 947 hits and 163 false accepts. Rank_2000 instead cuts 100 false accepts at a cost of 159 hits vs top1_2000. It misses by 682 hits and 31 unfamiliar accepts. No rolling pass or independent validation.
