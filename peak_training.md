# Train against the high-scoring tail of unfamiliar photos

Both reviewers approved. Inspired by [partial AUC optimization](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ca7998666c2e53cc1e882b7268414d8a-Abstract-Conference.html), use a fixed hard-negative subset selected inside each training fold. No claim of exact pAUC optimization. Follow [paired rejection](paired_rejection.md), 15 fields, fixed calibration pair cutoff, cross-category fitting and pooled two-spin calibration. Reproduce pointwise, doubled and same-photo arms.

Keep the pointwise term unchanged. For each training probe slot (one start and direction per spin) average correct search features as before, then pair with every selected negative peak. For negatives take one peak per probe slot over 18 absent searches using original confidence, averaging tied features. Select the largest ceil(5% of training probe slots) including all cutoff ties. Select separately within catalog type and compare positives only within that type, or pool across training types. Chairs count as one type. Unit pair mass per positive spin split uniformly among its valid photos then uniformly over selected peaks. Same-spin negative peaks allowed as they are searches where that spin was absent. Record selection concentration and category counts. Pooled mining may reward category shortcuts. Verify gradients, weight sums and unchanged raw decisions. Same 64-byte records, measured +/-90 catalog searches with 22 enrolled, >=85% accepted, both errors <1%, separate label-aware bounds. No independent data.

## Results

Run peak_training.py from CameraLab. All prior 15-input controls and raw decision counts reproduced. See [paired results](peak-training.csv), [calibration](peak-training-cal.csv), [selection](peak-training-selection.csv) and [hindsight](peak-training-bounds.csv). First denominators 1408 and 1688, rolling 68112 and 91672. False pairs 614/66704 and 31306/3447136 in every arm. Changes in this file are versus base15.

|Training|First correct / unfamiliar|Rolling correct|Unfamiliar|Wrong known|Hindsight first / rolling|
|---|---:|---:|---:|---:|---:|
|Pointwise|1050 / 18|48203|1203|34|1150 / 50887|
|Double|1052 / 22|48343|1220|34|1151 / 50871|
|Same image|1062 / 19|48718|1096|53|1149 / 51059|
|Within type|1100 / 23|50797|1748|37|1144 / 50813|
|Pooled|1034 / 18|47574|1010|25|1139 / 50805|

Neither passes. Within type gained 2594 correct but added 545 unfamiliar accepts net versus pointwise. Pooled avoided 193 net unfamiliar accepts but lost 629 hits. The strict rolling limits are 916 unfamiliar and 57896 correct. In full calibration fits one lamp supplied eight of 16 selected lamp slots each time. Pooled selection used 23 to 30 spins for 96 slots, including 38 to 73 sofa slots and sometimes zero lamp slots. Mean distinct accepted unfamiliar calibration spins after refitting fell from 2 to 0.875 for pooled mining. The threshold transfer and concentrated training negatives complicate interpretation. Even ideal thresholds on these two new scores were inferior to same-image training in rotating galleries. These are reused development searches.
