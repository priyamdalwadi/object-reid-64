# Where does the nearest rival check fail?

Both reviewers approved a descriptive audit of [rival_angles](rival_angles.md) top1_2000. Reproduce both folds and all starts with stored calibration gates. Compare hits, correct winners rejected by raw only, confidence only or both, and accepted absent probes. Inspect winner and runner-up differences in all 30 cues, scores above cutoffs and the fraction of false winners beating the hidden mate in a separate diagnostic. Never use the hidden score at inference. Count distinct directed pairs and probe views, eligible co-occurrences and ties. Report repeated searches and equal-pair summaries. These associations cannot establish causality. Same development data and gates, no additional validation.

## Results

Run rival_errors.py from CameraLab after rival_angles. [Counts](rival-errors.csv) and [cue summaries](rival-errors-cues.csv) reproduce all decision counts. All gaps positive. For correct winners 57373 accepted, 421 failed raw only, 3630 confidence only, 5866 both. The remaining 822 known searches ranked the wrong object first.

1047 unfamiliar accepts from 128 probe views and 38 directed pairs across starts (20 pillow, 11 planter, 4 stool, 3 light). Of those searches 105 had a winner above the hidden mate by more than 1e-8. The 1538 opportunities count only affected view/winner combinations and are selected on failure. Stool errors alone span all 272 such opportunities.

Fields w are winner values, d differences from runner-up, indexed as the original 15 then scaled 15. Mean DINO and SigLIP leads were .188 and .276 on unfamiliar accepts versus .264 and .299 for hits. These means are search-weighted. pair_mean weights each directed pair equally inside its fold, category, start and outcome. No causal conclusion.
