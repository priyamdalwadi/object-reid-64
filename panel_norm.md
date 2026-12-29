# Same-category reference score normalization

Two reviewers approved this development test following [cohort normalization](https://www.sciencedirect.com/science/article/abs/pii/S0167639310001202) and [our previous transfer failure](family_transfer.md). Reproduce the frozen within head on the original [ABO development split](lookalikes.md). Do not load any validation galleries. Per panel take the first 12 different training families in the frozen order. These identities helped train the head, but neither calibration nor evaluation shares their families. The setup assumes known gallery group and access to reference side views.

Compare raw with four transformations of each raw logit. Subtract mean and divide by population SD floored at one using (1) 264 off-identity reference comparisons within the panel, (2) the incoming probe against 12 reference codes or (3) 24 reference side probes against the candidate code. The fourth is the mean of (2) and (3). Every family contributes equally per role. Require complete finite support or stop. No gallery-fitted statistic or persistent candidate data beyond the 64 bytes.

Recompute the original pooled pair floor at 0.4 percent and [one-ID confidence gate](identity_gate.md) for each variant. Verify raw parity, fixed global and query ranks, first and rolling hits, both errors, distinct offenders, changes of leader and SD floors. Small reference sets may amplify noise. Training references can be unrepresentative of new classes. Keep failures and report shared memory and scoring cost separately.

## Results

[Run panel_norm.py](panel_norm.py) from CameraLab with the original ABO development data. [Panel counts](panel-norm.csv), [support distributions](panel-norm-support.csv). Raw decisions and gates reproduced. The floor applied once among 984 query SDs and once among 492 candidate SDs. No panel SD hit the floor.

| Normalization | First hits /264 | First unfamiliar /240 | Rolling hits /11088 | Unfamiliar /10080 | Affected IDs /252 | False pairs /454608 |
|---|---:|---:|---:|---:|---:|---:|
| Raw |247|1|10180|57|6|2398|
| Panel |154|0|6373|3|2|1562|
| Query |17|0|736|0|0|1452|
| Candidate |10|0|420|0|0|1804|
| Symmetric |11|0|432|0|0|1474|

Panel and query winners were unchanged. Candidate and symmetric changed 5322 and 3061 leaders across the 21168 rolling searches. The confidence rule based on extreme unfamiliar scores rejected most known views after standardization. None of the normalized arms is suitable.

Query correction uses 12 extra comparisons and 768 shared bytes. Candidate correction recomputed on demand needs 24 extra comparisons per candidate and 147840 shared bytes for the 24 side inputs (two float32 vectors of length 768 plus 16 bytes each). Symmetric needs both. Panel moments can be computed once and stored as two float64 numbers. These are per-panel costs excluding models and transient arrays.
