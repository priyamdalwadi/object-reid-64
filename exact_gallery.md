# Exact calibration over possible galleries

Two reviewers approved this development experiment. [Gallery-aware uncertainty](https://arxiv.org/abs/2408.14229) and [finite population ranks](https://real-statistics.com/other-key-distributions/uniform-distribution/order-statistics-finite-population/) motivate removing dependence on [one calibration gallery](gallery_cal.md). Freeze the 64-byte [pyramid](pyramid.md) Eigen 12 (panel error stability), Eigen 16 (accepted hits) and QR 16 (ranking), including fits and corrections. Replay original gates. Compare exact calibration with gap weights 0.25, 0.5 and 1 and two unfamiliar budgets, inclusive 2/236 or strictly below 1%. No reserve access.

Use all 280 calibration probes equally. Exclude each probe's own enrollment. Set the pair floor to allow at most 24/6116 of 280 x 139 nonmate pairs, since each has equal gallery inclusion probability. Independently for each probe consider uniform 22-subsets of 139 wrong identities. Sort descending. Winner index i and runner j > i (zero based) have multiplicity C(138-j,20). Verify sum C(139,22) and compare small problems to enumeration. Invalids retain denominator mass. Require two valid scores and a unique winner. Set confidence above the first over-budget value of top plus weighted gap with exact integer mass, excluding boundary ties. Check evaluation rows have zero or at least two valid scores. Keep first and rolling evaluation unchanged and report paired changes and both errors.

Prediction: less variation from gallery choice, potentially more rejections if rare high-scoring impostors occur outside the first gallery. Uniform subsets differ from cyclic evaluation. No additional independent samples or performance guarantee.

## Results

Run [exact_gallery.py](exact_gallery.py) from CameraLab with the pyramid caches. [All 126 panel rows](exact-gallery.csv) include directions, paired changes, thresholds, calibration rates and both errors. Original counts matched, including rejected positives. Integer weights agreed with enumeration for subsets of size 2, 3, 5 and 7 from seven candidates, including ties and missing scores. No evaluation probe had exactly one valid candidate.

| Code | Budget | Gap | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---|---:|---:|---:|---:|---:|---:|
|eig-12|original|0.5|109|5|15166|567|11550|
|eig-12|two|0.25|102|3|14128|385|9218|
|eig-12|strict|0.25|103|3|14312|458|9218|
|eig-12|two|0.5|103|3|13963|399|9218|
|eig-12|strict|0.5|105|3|14161|422|9218|
|eig-12|two|1.0|98|3|13510|527|9218|
|eig-12|strict|1.0|101|3|13862|629|9218|
|eig-16|original|0.5|109|6|15266|672|12672|
|eig-16|two|0.25|102|3|14125|370|9614|
|eig-16|strict|0.25|104|3|14381|385|9614|
|eig-16|two|0.5|102|3|14011|381|9614|
|eig-16|strict|0.5|103|3|14316|480|9614|
|eig-16|two|1.0|98|2|13539|496|9614|
|eig-16|strict|1.0|100|2|13891|552|9614|
|qr-16|original|0.5|108|6|15185|634|11682|
|qr-16|two|0.25|102|3|14152|378|9878|
|qr-16|strict|0.25|105|3|14436|411|9878|
|qr-16|two|0.5|103|3|14000|437|9878|
|qr-16|strict|0.5|103|3|14200|476|9878|
|qr-16|two|1.0|98|2|13578|538|9878|
|qr-16|strict|1.0|101|2|13936|616|9878|

Two means inclusive 2/236. Strict means below 1%. All 18 alternatives lost correct accepts relative to their own original control. The highest rolling result was QR 16 strict with quarter gap, 78.12% recognition, 0.415% unfamiliar and 0.385% false pairs. It lost 749 hits and avoided 223 unfamiliar accepts net. Its expected calibration unfamiliar rate after both gates averaged 0.998%, over twice the observed rate. The worst panel had 309/33040 unfamiliar accepts. All arms recorded zero wrong known accepts.

This rules out the specific uniform-gallery recalibration as an improvement here. Calibration and evaluation use different appearance clusters, and threshold transfer remains unreliable. Next isolate whether the ranking scores themselves can separate the highest-scoring impostors from genuine matches before further calibration changes. No independent validation or default change.
