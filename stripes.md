# Horizontal bands on the physical turntable

[LOMO](https://openaccess.thecvf.com/content_cvpr_2015/papers/Liao_Person_Re-Identification_by_2015_CVPR_paper.pdf) and [part pooling](https://arxiv.org/abs/1711.09349) motivate retaining height while discarding horizontal placement. Two reviewers approved an exploratory comparison on the 420 ALOI development objects. Keep [native processing with row position](physical.md), supplied masks, 12 setup IDs and the original cyclic fit, gate and evaluation splits. Use 32 neural bytes, two opposing cosine bytes, six geometry bytes and 24 appearance bytes.

Compare the previous four-quantile profile, a 12-byte control keeping the first and last quantiles per channel (52 active bytes), eight bands of mean Lab, six bands of mean Lab and gradient, and the 12-byte profile plus four bands of Lab. Split original silhouette bounding rows by floor of fractional pixel-center height times band count. Within the native 3 by 3 eroded mask require eight pixels per band. Use OpenCV uint8 Lab and 48 log1p of Sobel magnitude divided by four as in native_image.py. Average unquantized supported enrollment band statistics across opposing views. Clamp to 0..254 and round then add one, reserving zero for missing. Use the same codes for single probes. Omit missing bands and reject comparisons with no overlap. Keep every trial in denominators.

Use log1p of mean absolute difference per channel over common bands and separately include log1p of maximum absolute difference. Existing global distances unchanged. Compare both aggregations per band layout with refitted original heads and gates. Report original and rolling galleries, both directions, coverage, rank and errors. Expect labels to move little vertically, but asymmetric detail and mask noise could make maxima unreliable. No independent objects or live camera.

[Run stripes.py](stripes.py) from CameraLab after the native study. [Counts](stripes-summary.csv), [all shifts](stripes-shifts.csv), [coverage](stripes-coverage.csv). Global reproduced all prior shifts. Seven views lacked bands at every resolution. Missing bands were 40/6720, 90/10080 and 185/13440 respectively at 4, 6 and 8 bands. Known unavailability stayed at 198/18480, absent invalids at 472/99120. The baseline has 11 inputs, short 11, hybrid 14 or 17, six-band 9 or 13 and eight-band 8 or 11.

| Layout | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | Wrong pairs /2568720 | Rank /18480 |
|---|---:|---:|---:|---:|---:|---:|
| Global |94|8|12675|930|6380|17749|
| Short |96|5|12732|914|5654|17730|
| Hybrid |95|9|12621|988|6182|17844|
| Hybrid + max |96|12|12744|1143|6094|17794|
| Six |89|6|12260|681|4752|17849|
| Six + max |92|9|12313|827|7084|17844|
| Eight |91|6|12197|646|4950|17863|
| Eight + max |95|8|12254|736|6666|17922|

The eight-band maximum variant ranked best but lost 421 correct acceptances versus global. Short gained 57 hits with fewer errors. Hybrid + max exceeded the unfamiliar budget. No independent validation.

## Physical score limits

Two reviewers approved a follow-up on global, short and eight bands with maximum differences. Extend the [shared threshold diagnostic](ceilings.md) to this [open-set](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w6/papers/Gunther_Toward_Open-Set_Face_CVPR_2017_paper.pdf) test. Freeze heads. Compare the existing gate with a joint fit on all 140 overlapping shifts in the third panel only. For each raw floor search the weakest feasible extra cutoff on gap or top plus half gap, maximizing correct hits under strict integer budgets: at most 330/33040 unfamiliar and 8562/856240 false pairs per calibration panel. Use ceilings.maximum with full precision, breaking ties between these candidate solutions by fewer unfamiliar, fewer pairs, higher raw then higher extra cutoff. Apply unchanged to first and all shifts. Report invalid, wrong or tied first ranks, raw and additional confidence rejections, and accepted errors. Separately compute pooled hindsight limits under both strict 1% budgets. Never deploy hindsight cutoffs. Retain invalids, probe directions and repeated ID counts.
### Results on development objects

[Runner](turn_limit.py) | [Panel and pooled counts](turn-limit-results.csv) | [Shared hindsight limits](turn-limit-hindsight.csv)

All baseline counts reproduced. Short with the sum gate had the most correct acceptances across shifts (13,048/18,480, 70.61%) but 998/99,120 unfamiliar accepts exceeded the strict allowance by seven. False pairs were 2,486/2,568,720. The first galleries alone gave 99/132 correct, 5/708 unfamiliar and 24/18,348 false pairs. Across all shifts the best tested setting meeting both error budgets was the unchanged short baseline (12,732 correct, 914 unfamiliar, 5,654 false pairs).

Of 5,432 missed short sum trials, 198 were invalid and 552 lost first rank or tied. The raw floor rejected 4,112 correct leaders and the additional confidence test rejected 570. Even choosing a shared pair of thresholds after seeing the outcomes recovered at most 13,012 hits (eight bands with maximum differences and gap) under both budgets, against 15,708 needed. This limit only covers these shared rules. Calibration used different thresholds per panel. These are overlapping galleries of 420 development objects. The independent reserve remains untouched.
