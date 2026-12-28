# Bounded interactions in the physical pair scorer

Feature and protocol reviewers approved seven development arms. Motivated by [match score fusion](https://www.stt.msu.edu/~sdass/papers/nandakumar-likelihood-ratio-fusion.pdf) and [polynomial feature expansion](https://introml.mit.edu/notes/feature_representation.html). The earlier [boosting test](ceilings.md) used catalog features. Here the question is whether smooth interactions under the physical tail-risk loss rescue genuine matches without accepting lookalikes.

Keep the [two-way](two_way.md) 2026 control, 64-byte records, three ALOI development panels and four cross-fitted training blocks. Preserve the twelve standardized pair features z and fit scaler only on eligible fitting rows with original weights. Add a times tanh(z_i) times tanh(z_j) for each unordered pair in one of three sets (diagonal only, distinct only, or both), with a either 0.5 or 1. No additional standardization. Keep ID30 risk and L2 fixed. Smaller a raises the effective penalty for interactions. Use identical transforms for both reference paths, calibration and evaluation. Refit first-gallery thresholds allowing 24 of 6116 nonmatches and two of 236 unknowns with gap weight 0.5.

Check original counts, gradients, convergence, first and rolling panel results, rank, errors, raw hits, shared coefficients and derivative sign changes against the linear term on valid evaluation pairs. Squares may soften outliers but penalize strong agreement. Many interactions could overfit rare training failures. No reserve access.

## Results

[Run interactions.py](interactions.py) in CameraLab after two-way setup. [Counts](interactions.csv) and [training checks](interactions-fit.csv). The original scores and audited counts reproduced. All 21 fits converged. Maximum absolute gradient was below 5.2e-7 and numerical gradient discrepancy below 8.3e-11. Squares, cross terms and both add 12, 66 and 78 float64 coefficients (96, 528 and 624 shared bytes). Each record is still 64 bytes.

| Terms and scale | First hits /132 | First unfamiliar /708 | Rank /18480 | Correct above pair floor | Accepted correct | Unfamiliar /99120 | False pairs /2568720 | Wrong known |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear |105|7|18064|16496|14375|802|10384|0|
| Squares 0.5 |106|7|18072|16496|14295|810|10714|0|
| Squares 1 |105|7|18075|16474|14174|775|10208|0|
| Cross 0.5 |106|9|18071|16496|14415|932|9922|14|
| Cross 1 |106|13|18052|16540|14377|1128|11462|14|
| Both 0.5 |106|10|18071|16496|14393|966|10098|14|
| Both 1 |106|14|18065|16584|14436|1139|11836|14|

The strongest expansion gained 61 accepted hits but added 337 unknown accepts. It reversed local derivative sign relative to its own linear coefficient on 5.57 to 7.85 percent of valid pair-channel entries before reference corrections. This diagnoses nonmonotonicity without proving the cause of errors. Even cross 0.5 exceeded 1% unfamiliar accepts in panel zero (373/33040). Squares 0.5 gained one first-gallery hit while losing 80 across shifts.

Panel one remained below 5236/6160 hits even before confidence rejection, with a best raw count of 5104. Its baseline false-pair count was 1650/856240 compared with 6754 on panel zero under the same calibration recipe. Investigate whether calibration transfers across panels. Keep the original scorer. These are overlapping development trials only.
