# Two-sided reference normalization

Both agents approved this physical development study. Related [local scaling](https://arxiv.org/abs/1710.04087) and [candidate corrections](candidate.md). Freeze the augmented four-view ID30 head. Compare unchanged, setup maximum and fitting top-four candidate corrections at weight 0.25. Cross each with subtraction of zero, 0.25 or 0.5 times the mean of the four strongest raw scores of the incoming probe against the fitting panel's 128 records. These are the same final-map 64-byte front/back fingerprints as regular enrollment, distinct from calibration and evaluation. Keep invalid slots without substitution, zero offset below four usable comparisons. Neither adjustment sees the other's results. Fit references are in-sample for the projection.

Refit both first-gallery thresholds on adjusted logits. Check zero-query counts, valid masks, winner, ties and gaps. Query offsets cannot improve ranking directly. They may penalize genuine matches to common objects. Report paired changes, coverage, shared bytes, extra pair work, both error budgets and first versus rolling galleries. The fixed probe bank requires 8192 bytes independent of gallery size. No persistent per-object offsets, probe batching dependence or reserve access.

## Development results

[Runner](two_way.py), [counts](two-way.csv) and [costs](two-way-cost.csv). All three zero-query controls reproduced. Query adjustments preserved score ordering, valid masks, ties and gaps within tolerance. The 128-record bank supplied 126 to 128 valid records per panel, with no fallback for valid queries. In one PC batch, packing and scoring 280 queries against this bank took 27 to 32 ms after feature extraction. Each query needs 128 additional comparisons. Combining the setup maximum with query normalization requires 166616 shared reference bytes plus the existing shared models and temporary workspace.

| Candidate correction | Query weight | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---:|---:|---:|---:|---:|---:|
| None |0|104|11|13920|954|5016|
| None |0.25|103|8|13987|884|4620|
| None |0.50|102|5|13876|750|4312|
| Setup max |0|105|7|14158|701|4048|
| Setup max |0.25|105|7|14313|777|3674|
| Setup max |0.50|104|5|14228|702|3674|
| Fit top four |0|106|10|14361|983|4158|
| Fit top four |0.25|104|9|14309|998|3894|
| Fit top four |0.50|103|7|14302|950|4268|

Setup max with query coefficient 0.25 rescued 246 correct trials and lost 91 relative to setup max alone. Unfamiliar accepts were 256, 260 and 261 of 33040 per rolling panel. It accepted 838/2420 large width changes and had zero wrong known accepts. Neither first nor rolling galleries met the recognition target.

## Follow-up on decision limits

Both reviewers approved freezing setup maximum and query top-four adjustments at 0.25. Compare the original first calibration gallery rule with raw pair allowances strictly below 0.2%, 0.4% and 0.6% (12, 24, 36 of 6116) crossed with confidence equal to top score plus 0.5, 1 or 2 times the runner-up gap. Calibrate confidence independently on all 236 calibration unknowns (at most two accepts). Reject ties, retain missing trials and verify baseline parity. Larger gap weights may reward isolated accidental winners.

Separately compute a pooled shared-threshold hindsight limit for each gap weight on first and all galleries using [the existing search](ceilings.py) with both strict 1% error constraints. These shared cutoffs cannot be used for selection or deployment and need not bound panel-specific calibrated gates. Development only.

### Gate results

[Runner](two_way_gates.py), [calibrated counts](two-way-gates.csv) and [retrospective limits](two-way-hindsight.csv). Original counts reproduced. Ranks stayed fixed and pair counts agreed for all confidence weights within a raw budget.

| Pair allowance | Gap weight | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---:|---:|---:|---:|---:|---:|
| 12 |0.5|105|7|14313|777|3674|
| 12 |1|102|7|13831|708|3674|
| 12 |2|97|5|13378|708|3674|
| 24 |0.5|105|7|14375|802|10384|
| 24 |1|102|7|13918|810|10384|
| 24 |2|99|5|13605|849|10384|
| 36 |0.5|105|7|14375|824|19954|
| 36 |1|102|7|13918|848|19954|
| 36 |2|99|6|13609|924|19954|

At 24 and 0.5, all 62 additional hits came from panel two. Unfamiliar accepts were 256, 260 and 286 of 33040 each. Wrong pairs were 6754, 1650 and 1980 of 856240 each. Recognition was 5364, 4245 and 4766 of 6160 respectively. No enrolled probe was accepted as another identity. First galleries still missed eight required hits. Repeated development comparisons may favor these settings.

The best pooled hindsight result over the three gap weights was 14687/18480 (79.48%), still 1021 below 15708. On first galleries the best was 110/132 versus 113 required. These limits only describe shared cutoffs for the fixed scores and tested rules. No independent evaluation.
