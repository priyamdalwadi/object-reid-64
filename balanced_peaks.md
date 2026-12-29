# Does equal influence per negative identity improve rejection?

Both reviewers approved. Motivated by [identity sampling and hard negatives](https://arxiv.org/abs/1703.07737), compare the frozen [peak training](peak_training.md) procedure in separate within-type and pooled training. Reproduce unweighted 5% controls. Compare retaining those slots but giving each represented negative spin equal total weight, then selecting the most confusing probe slot of every training spin. Include all cutoff ties and split mass equally among each selected spin's qualifying slots. Per positive spin the total paired loss mass remains one. Keep pointwise loss unchanged. Report negative weight shares, effective identities (inverse sum of squared spin shares), calibration shift and results. Including easy objects could dilute the signal.

Keep category cross-fitting, 15 fields, eight models, matching 64-byte records and original raw 0.1% calibration floor. Confidence must exceed the third-highest eligible unfamiliar calibration spin peak. Check controls, raw decisions and first and rolling metrics. Retrospective limits are separate. Same development targets of >=85% correct at +/-90, both errors <1%, no independent access.

## Results

Run balanced_peaks.py from CameraLab after peak_training.py. All controls and raw counts reproduced. [Weights](balanced-peaks-selection.csv), [thresholds](balanced-peaks-cal.csv), [search counts](balanced-peaks.csv), [diagnostic limits](balanced-peaks-bounds.csv). First denominators 1408 known and 1688 unfamiliar. Rolling denominators 68112 and 91672. All arms passed 614/66704 and 31306/3447136 wrong pairs. Paired changes in CSV are relative to type15.

|Selection|First correct / unfamiliar|Rolling correct|Unfamiliar|Wrong known|Hindsight first / rolling|
|---|---:|---:|---:|---:|---:|
|Within type control|1100 / 23|50797|1748|37|1144 / 50813|
|Within type equal top 5%|1083 / 22|50188|1704|37|1151 / 50769|
|Within type every spin|1064 / 21|49129|1422|48|1150 / 50902|
|Pooled control|1034 / 18|47574|1010|25|1139 / 50805|
|Pooled equal top 5%|1039 / 19|47689|1029|18|1150 / 50939|
|Pooled every spin|1055 / 21|48509|1240|34|1151 / 50879|

The largest negative weight in the lamp pool fell from 50% to 2.5% using every spin. Pooled effective identity count in final fits rose from 16.1-19.4 to 23-30 with top-5% reweighting and 240 with every spin. Mean distinct unfamiliar calibration spins accepted after refitting shifted from 0.875 to 1.25 and 2.25 respectively, versus two before refit. Reweighting changed concentration as intended. Within-type balancing lost recognition and pooled balancing increased unfamiliar accepts. Even optimizing both gates with evaluation labels reached at most 50939 hits against 57896 required at an unfamiliar cap of 916. All local and relaxed maxima agreed. Do not adopt. Repeated development searches only.
