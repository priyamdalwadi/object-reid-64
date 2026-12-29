# Score transfer between appearance groups

Two reviewers approved this development diagnostic. [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html) motivates examining rejection at fixed coverage. We instead target correctly accepted recognition. This gives no guarantee on unfamiliar objects.

Freeze the four [conditional controls](conditional.md) including the 64-byte records, head and supports. For each of three training panels audit both remaining panels using the same fitted model. Report valid mate and strongest wrong scores per probe and rolling known true-winner and unknown confidence quantiles plus coverage. Compare changes in medians at fixed fit and at fixed scored panel. Training changes include setup, palette and reference bank changes. With six cells we cannot infer causal effects.

Swap calibration and evaluation as separate directions without retraining. In each direction set the original 24/6116 pair floor on the first calibration gallery. Replay the independent first-gallery confidence rule. Alternatively set the highest inclusive top plus half-gap cutoff giving at least 85%, 87.5% or 90% correct accepts on all 6160 rolling calibration known trials. Use integer ceilings, unique correct raw-passing winners only, and keep ties at the cutoff together. With insufficient eligible winners disable the confidence veto and flag infeasibility. Keep invalids in denominators. Check original controls and unchanged raw counts. Report first and rolling results, both directions, both error budgets and wrong known accepts for calibration and evaluation. Do not select by evaluation performance.

Prediction: genuine-score thresholds may stabilize recall but vary with panel difficulty and let too many lookalikes through. Rotations of roles and overlapping galleries reuse the same identities. No independent data.

## Findings

Run [coverage_gate.py](coverage_gate.py) from CameraLab after the conditional study. [Panel statistics](coverage-scores.csv) and [all 384 calibration and evaluation rows](coverage-gate.csv). All four original controls reproduced. Changing only confidence left raw pair counts and ranks unchanged.

Mean absolute differences across four encoders times three matched contrasts, in each pipeline's score units. Closest uses all 139 nonmates. True confidence uses unique correctly ranked winners before thresholds. Unfamiliar confidence uses unique unfamiliar winners. Medians and percentiles describe valid comparisons, while rejection rates retain invalid trials.

| Statistic | Change scored panel, fix fit | Change fit, fix scored panel |
|---|---:|---:|
| Mate median |0.304|0.100|
| Closest nonmate median |0.238|0.135|
| True confidence median |0.456|0.220|
| True confidence 15th percentile |0.878|0.278|
| Unfamiliar confidence median |0.303|0.145|
| Unfamiliar confidence 99th percentile |0.628|0.627|

Typical scores moved more with the objects. Extreme unfamiliar scores moved about as much under changes in training and references. With Eigen uniform and training panel 2, the lower 15th percentile of genuine confidence fell from 4.505 on panel 0 to 3.275 on panel 1. Calibrating for 85% on panel 0 produced 5238 correct accepts there and 4390 on panel 1 out of 6160 each. Conversely calibration on panel 1 with training panel 0 led to 5757 hits on panel 2 but 1686 unfamiliar accepts of 33040.

Rolling evaluation ranges across four pipelines. Each row has 18480 known and 99120 unfamiliar exposures per pipeline. Pair errors remained between 8382 and 12672 of 2568720. Forward refers to the original roles.

| Direction | Target | Correct range | Unfamiliar range |
|---|---|---:|---:|
| Forward | Original |15266-15473|672-941|
| Forward | 85% |15439-15683|1886-2392|
| Forward | 87.5% |15806-16098|2358-2691|
| Forward | 90% |16172-16522|2659-3049|
| Reverse | Original |15651-15881|2493-2776|
| Reverse | 85% |15452-15673|2964-3076|
| Reverse | 87.5% |15803-15893|3286-3669|
| Reverse | 90% |16033-16247|3881-4103|

The raw ceiling made 4, 8 and 8 of 24 calibration cases infeasible at the three targets. No target-based evaluation passed the unfamiliar budget, even pooled. None passed all first-gallery targets either. The original gate itself failed under role reversal. A genuine-score target alone cannot transfer reliably here. Keep the controls and prioritize cues that distinguish similar objects across groups. No reserve use.
