# Do the most confusing same-category pairs teach a better decision?

Two agents reviewed both variants before training. [Multi-similarity mining](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wang_Multi-Similarity_Loss_With_General_Pair_Weighting_for_Deep_Metric_Learning_CVPR_2019_paper.pdf) compares positives with hard negatives. [Partial AUC](https://proceedings.mlr.press/v162/zhu22g.html) targets restricted error regions. Here adapt our [physical tail study](tail_risk.md) to [ABO](cue_ablation.md) with full tail weight and separate panel thresholds.

Freeze all 64 bytes, 15 standardized inputs and smooth control. Fit only verifier weights with equal positive and negative mass. For each class minimize eta plus mean softplus(loss - eta, temperature .02) divided by tail fraction, using logistic losses and independent eta. Use worst 15% genuine and 1% wrong within-panel pairs pooled globally or averaged over six panels with their own eta. Same ridge as control (squared slopes / 960). Check finite differences and convergence. Count distinct probe and candidate IDs in empirical tails including fractional boundary row. Global may concentrate on a few confusing pairs. Equal weighting could improve consistency but 12 positive probes per panel is small.

Recalibrate each on same six disjoint calibration panels, at most 823 / 411840 raw passes and confidence above all absent winners. Reproduce all control counts exactly. Report first and rolling galleries, both directions, known errors, rank, absent accepts and raw pair errors by start and category. Same 252 original and 387 extra development listings, 22 enrolled per shift, two opposite views, individual +/-90 degree queries. Correlated repetitions. Require >=85% correct accepted, <1% absent and <1% pair errors together. No fresh holdout or physical transfer claim.

## Outcome

Rolling galleries, with repeated observations of the same listings. Each column shows counts.

|Training|Original correct /11088|Absent /10080|Pairs /454608|Extra correct /68112|Absent /251432|Pairs /6961856|
|---|---:|---:|---:|---:|---:|---:|
|Control|9218|13|1452|41023|2102|40106|
|Global|9538|17|1474|42371|2589|45122|
|Per panel|9624|21|1650|43141|2893|46024|

Both trained heads clear all three pooled point targets on original development data only. Per panel gets 86.80%, 0.21%, 0.36% there but 63.34%, 1.15%, 0.66% across the four extra categories and four starts. Even first galleries there miss, with 491/704 correct and 42/2392 unfamiliar accepts. No promotion.

Ranking on extra data improved by just 154 (65030 to 65184). Of 65184 correctly ranked, 22043 were rejected. Known wrong accepts doubled from 7 to 14. Pillows improved from 4165 to 4921 of 21296. Planters accounted for 368 additional unfamiliar accepts. The raw and confidence cutoffs moved from 0.086 and 6.664 to -1.399 and 5.845 on a different score scale.

All controls replicated. Maximum gradient below 5e-8. The global hardest 188 wrong rows covered 70 probe and 68 gallery identities. Per panel the hardest 32 wrong rows covered 10 to 16 probe IDs and 12 to 17 gallery IDs. These are empirical counts rounded up, while training uses smooth weights. Three of six training panels are chairs. Equal panel weights do not imply equal category weights. No independent validation, shoe or vehicle transfer inferred.

Run [panel_risk.py](panel_risk.py) after cue_ablation in CameraLab. See [all groups and starts](panel-risk.csv) and [solver checks](panel-risk-fit.csv).
