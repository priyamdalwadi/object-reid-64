# Estimating difficulty from enrolled fingerprints

[Zhong et al.](https://openaccess.thecvf.com/content_cvpr_2017/papers/Zhong_Re-Ranking_Person_Re-Identification_CVPR_2017_paper.pdf) exploit neighborhood structure in re-identification. Here we test a common shift in score thresholds, preserving the entire ranking. Both agents reviewed before execution. Repeat only the four excluded-type fits from [category drop](category_drop.md). No new test data.

For each cyclic gallery take the median nearest-other cosine on 312 decoded signs (distinct indices, identical codes count as 1). Regress gallery medians of genuine pair scores and absent confidence on this scalar with intercept, equal panel sizes. Center shifts on fit means. Cross-fit by leaving out each calibration panel for calibration predictions. Use all six for evaluation. Compare zero, half and full shifts with grouped two-ID threshold selection per arm. Record slope stability and extrapolation. Verify zero parity, ranks and gaps. The extra computation uses existing 64-byte records. Nonzero arms are contextual. Report unchanged standalone pair errors separately. Same first and rolling targets. Median shifts may miss tail behavior and overlapping galleries provide only six calibration panels.

## Results

Run gallery_density.py from CameraLab. All eight unadjusted checks reproduced. The [audit](gallery-density-audit.csv) shows the raw slope changed sign with the omitted calibration panel in every fit. 121/1548 rotating galleries lay outside the fitted density range. All rank and gap assertions passed.

Shift | First hits /1408 | First unfamiliar /1688 | First false pairs /66704 | Rolling hits /68112 | Rolling unfamiliar /91672 | Rolling false pairs /3447136 | Rolling wrong known
---|---:|---:|---:|---:|---:|---:|---:
Standalone | 1175 | 48 | 181 | 56141 | 2987 | 7876 | 145
Half contextual | 1111 | 32 | 261 | 54071 | 2299 | 11320 | 36
Full contextual | 1022 | 31 | 354 | 53729 | 3417 | 15857 | 146

Reject both adjustments. Half strength prevented a net 688 unfamiliar accepts at a cost of 2070 correct decisions. Full strength worsened all three pooled rolling metrics. See [counts](gallery-density.csv). These development results do not supersede independent validation. [ILIAS](https://openaccess.thecvf.com/content/CVPR2025/papers/Kordopatis-Zilos_ILIAS_Instance-Level_Image_retrieval_At_Scale_CVPR_2025_paper.pdf) reports benefits from supervised multi-domain adaptation in a different retrieval task. Testing generalization of the representation itself remains a priority.
