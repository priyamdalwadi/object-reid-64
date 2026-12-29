# Sequential calibration with fixed pair budgets

[Order statistic cutoffs](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) motivate a simpler alternative to optimizing two thresholds at once. No formal risk guarantee for these dependent views. Reproduce [cue_rivals](cue_rivals.md) top1, margin and rank four-start controls. Both reviewers approved and warn that an overly tight raw cutoff caps recognition.

For each fold on 1647360 calibration nonmates allow floor(N/d) raw passes for d=2000, 4000 or 8000. Set threshold just above the first forbidden score, excluding ties. Use the same rule on unfamiliar confidence, allowing 17 of 34560, either among raw survivors only (sequential, primary margin d=4000) or on all unfamiliar searches independently. No confidence restriction if already within budget. Require finite confidences for unique winners. Verify nested decisions, raw eligibility, realized budgets, distinct offenders, paired changes and control parity. No evaluation cutoffs. Same 387 development products, first and rolling 22-entry galleries, measured +/-90, >=85% correct accepted and both errors <1%, 64 bytes. No independent test.

## Results

[Counts](stable-gates.csv), [threshold audit](stable-gates-audit.csv), [paired changes](stable-gates-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|top1_2000|1196 / 13|57373|1047|4642|84|58314|
|top1_ind2000|1173 / 12|56075|969|5280|42|58314|
|top1_seq2000|1173 / 12|56075|969|5280|42|58314|
|top1_ind4000|1160 / 12|55487|822|3344|42|58314|
|top1_seq4000|1160 / 12|55487|822|3344|42|58314|
|top1_ind8000|1148 / 10|55066|772|2596|42|58314|
|top1_seq8000|1178 / 13|56605|1058|2596|84|58314|
|margin_2000|1213 / 13|58320|1210|3872|84|58283|
|margin_ind2000|1191 / 17|56813|1014|5280|81|58283|
|margin_seq2000|1191 / 17|56882|1071|5280|81|58283|
|margin_ind4000|1176 / 15|56255|837|3344|81|58283|
|margin_seq4000|1179 / 15|56476|1035|3344|81|58283|
|margin_ind8000|1163 / 12|55775|786|2596|81|58283|
|margin_seq8000|1189 / 16|57241|1129|2596|91|58283|
|rank_2000|1193 / 13|57214|947|4180|70|58375|
|rank_ind2000|1190 / 14|56708|960|5280|63|58375|
|rank_seq2000|1190 / 14|56708|960|5280|63|58375|
|rank_ind4000|1174 / 14|56117|797|3344|63|58375|
|rank_seq4000|1174 / 14|56117|797|3344|63|58375|
|rank_ind8000|1160 / 11|55647|742|2596|63|58375|
|rank_seq8000|1176 / 16|56577|1038|2596|91|58375|

Run stable_gates.py from CameraLab. All three joint controls reproduced. The raw gates allow at most 61959, 59765 and 58167 genuine correct winners. At d=4000 the primary gained 221 hits versus independent but increased unfamiliar accepts by 198. No pass. The most correct among arms meeting both rolling error limits was margin_ind4000, 56255 hits, short by 1641. Hindsight repeats by design as the underlying scores do not change. No independent validation.
