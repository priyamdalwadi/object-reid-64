# Can a better rejection rule rescue unseen types?

Both agents reviewed. Repeat the [eight type exclusions](category_drop.md), same 64-byte records and calibration, auditing all baseline counts. Locally cache full scores by model version, omitted type, fold and ordered panel. No holdout access. Following [softmax confidence](https://arxiv.org/abs/1610.02136) and [earlier rival pooling](opponents.md), add 0, 0.5 or 1 times (winner raw minus log-mean-exp of the other 21 raw scores) to final confidence. This is softmax log odds plus a constant. Verify unique winners and unchanged scores and ranks. Refit both thresholds on calibration alone with grouped two-ID limits. Report first and rolling accepted correct, unfamiliar, wrong known and pairwise errors. This may double count the existing gap.

After freezing results, separately audit first and rolling [retrospective limits](gate_rectangles.md) for each variant. Allocate the strict pooled unfamiliar budget (16 first, 916 rolling) across eight models by exact integer DP. Optimize one threshold pair per model using evaluation labels with strict local pair caps and again ignoring pair costs. The latter is an upper bound on pooled two-gate performance. Check small brute force, dominance and local-cap reproduction. The objective is >=85% correctly accepted at +/-90 and <1% for each error. Hindsight thresholds are never deployed.

## Results

Run excluded_cache.py then excluded_odds.py from CameraLab. All eight controls and calibration thresholds reproduced. [Counts](excluded-odds.csv) and [bounds](excluded-odds-bounds.csv). First denominators are 1408 known and 1688 unfamiliar. Rolling denominators are 68112 known, 91672 unfamiliar and 3447136 wrong pairs.

|Weight|First correct / unfamiliar|Rolling correct|Unfamiliar|Wrong known|False pairs|First hindsight|Rolling hindsight local / relaxed|
|---|---:|---:|---:|---:|---:|---:|---:|
|0|1175 / 48|56141|2987|145|7876|1177|52885 / 52885|
|0.5|1116 / 32|53625|2214|31|12606|1171|52047 / 52079|
|1|1097 / 32|52691|2349|19|14124|1171|51683 / 51683|

Reject both bonuses. Brute force checks and independent cell sweeps passed. For the unchanged scores the exact pooled maximum with one pair of cutoffs per fit was 52885, short of the required 57896. The calibrated control gets more correct decisions only by exceeding the unfamiliar cap. Even dropping the wrong-pair constraint did not close the gap. This is a bound on these particular rectangular rules, not on the 64-byte representation. Individual type-fold budgets are separate from pooled allocation. At their own unfamiliar limits the two pillow models reach just 3800/10736 and 5149/10560. Repeated searches share queries.
