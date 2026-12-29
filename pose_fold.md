# Multiple starting angles during training and calibration

[Viewpoint-aware ReID](https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhou_Viewpoint-Aware_Attentive_Multi-View_CVPR_2018_paper.pdf) motivates studying viewpoint variation. Here use actual [ABO spin frames](azimuth.md) for data augmentation with no extra views at inference. Two reviewers approved four development arms. Cross original versus all four starting angles for smooth training with original versus all four for calibration.

Only retrieve new views for the 240 original training and 240 calibration spins. Verify family separation, image hashes and angle order. Stop on missing files or cross-ID collisions. Keep training means and scaler at their original values. Average the smooth loss over equally weighted starting angles and probes. Use 39 same-panel, same-start nonmates per probe and unchanged squared penalty over 960. Allow 823 or 3294 pair passes on 411840 or 1647360 calibration comparisons. Require confidence above every unique unfamiliar calibration winner across included starts. Keep 64 bytes per enrollment and both individual 90-degree probes.

Verify original fixed and azimuth decisions, then report all arms on identical 387 development spins at all four starting angles. Report matched gains and losses, worst starts, and original 252 at zero separately. Do not select the best orientation per object. The repeated angles are dependent. Extra training might help viewpoint transfer while more calibration extremes could make rejection too strict.

## Results

[Decisions](pose-fold.csv), [calibration and weights](pose-fold-fit.csv), [extra training and calibration views](pose-fold-manifest.csv). Run pose_fold_fetch.py then pose_fold.py from CameraLab with the original azimuth caches. All 1920 added images verified, zero repeats or fallback crops. Baseline counts and numerical gates reproduced. The four-start fit converged in 61 iterations with gradient below 1.4e-8 and finite difference discrepancy below 1.2e-10.

| Training starts | Calibration starts | Original hits /11088 | Extra hits /68112 | Extra unfamiliar /251432 | Extra false pairs /6961856 |
|---|---|---:|---:|---:|---:|
| 1 | 1 |9218|41023|2102|40106|
| 1 | 4 |9158|40376|1982|41712|
| 4 | 1 |9010|39697|1771|47256|
| 4 | 4 |8693|38393|1612|47256|

Each extra total pools four starts with 17028 known searches per start. First galleries separately had 482, 476, 467 and 461 correct of 704. The weakest rolling starts in row order were 0 (9593), 90 (9466), 0 (9326) and 0 (9016). Every adaptation lost recognition across all four categories when averaged over starts. Four-start training increased rank hits from 65030 to 65073 but raised pair errors and reduced accepted hits. Four-start calibration tightened confidence for both models. The full change improved only one of 387 objects at start zero and hurt 45, with 150 never accepted versus 138 originally.

Keep the original fit and calibration. No new approach achieved the target. More starting angles reused training identities and cannot substitute for independent objects. The measurements describe the 64-byte matcher on these catalog spins, with no edge timing inference.
