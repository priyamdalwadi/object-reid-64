# Can visible surface properties predict the required score?

[Quality-informed score fusion](https://pubmed.ncbi.nlm.nih.gov/18084063/) motivates testing appearance as a predictor of query difficulty. Both reviewers approved. Add summary statistics from four already extracted bands of the incoming query only. Use the mean and population deviation of valid L, a, b, log1p edge and log1p relative vertical contrast codes plus valid fraction. Zero deviation for a singleton, zero summaries if empty. Verify support. Standardize with weighted training moments only, unit divisor for constant inputs. Apply tanh divided by sqrt(11), then center. Represent its self outer product by the upper triangle with sqrt(2) on off-diagonals. No division by the feature norm.

Repeat probe_gallery cyclic and compare aspect plus appearance, adding appearance to cyclic (primary), and further adding centered quadratic terms. Keep ridge .1, same calibration, ranking, 64 bytes, first and rolling +/-90, >=85% recognition, <1% each unfamiliar and raw. Expect possible gains on low texture but lighting or framing shortcuts could hurt. Audit paired changes by support, fold and start. Reused development data only.

## Results

Run probe_appearance.py. All 64 cyclic rows reproduced. [Counts](probe-appearance.csv), [gates](probe-appearance-audit.csv), [paired by valid bands](probe-appearance-paired.csv).

|Predictors|First correct /1408|First unfamiliar /1688|Rolling correct /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight correct|
|---|---:|---:|---:|---:|---:|---:|---:|
|Cyclic|1208|19|58224|877 + 750|6666|46|55455|
|Surface and aspect|1098|27|52008|553 + 668|6776|0|50288|
|Add surface|1202|17|57959|891 + 722|6666|44|55951|
|Add quadratic|1217|23|58533|970 + 836|7216|80|55288|

The primary arm gained 355 genuine hits and lost 620. It added 35 unfamiliar accepts for three supported bands and saved a net 49 with all bands supported. The retrospective result improved by 496, still 1945 below target. Quadratic features raised recognition but worsened rejection. All failed both rolling unfamiliar limits. Repeated development observations only.
