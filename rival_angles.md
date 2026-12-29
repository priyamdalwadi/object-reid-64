# Four-start calibration of rival verification

[Uncertainty under shift](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html) motivates testing calibration transfer. Keep [rival_fields](rival_fields.md) control, top1 and top3 models and all evaluation scores. Compare zero-only calibration with pooled 0/45/90/135 starts on the same 240 calibration products from [pose_fold](pose_fold.md). Use identical gate sweep, calibration raw cap .5% and unfamiliar cap .2% (top3 primary), .1% and .05% exploratory. No evaluation cutoffs.

Both reviewers expect possible recall loss. Check equal exposure and identity alignment, reproduce controls, report integer budgets and count distinct offending spins. Same +/-90, first and rolling galleries on 387 development products, 64 bytes, >=85% correct and both errors <1%. Repetition limits independence.
