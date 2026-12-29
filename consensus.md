# Does agreement survive the acceptance filter?

Two reviewers approved this development experiment. Following [stacked generalization](https://www.sciencedirect.com/science/article/abs/pii/S0893608005800231), estimate confidence using predictions on separate training objects. Repeat [dual gate](dual_gate.md) in both folds. Same 64 bytes, original pair scores and winners, same raw gates. No new validation products.

Reproduce scaled score with original half lead. Veto if scaled lead <=0 at the unchanged confidence threshold. Measure losses and prevented false accepts among actual accepted searches. Separately train three standardized logistic confidence models per fold (C=1, weight 1/84 per search) on all six zero-start panels of 252 former original evaluation IDs (251 families) disjoint from both base fitting and calibration. Train only on unique primary winners. Positive iff correct known. Keep mistaken known winners as negatives. No calibration or evaluation data for scaling.

Use original and scaled scores of the original winner and both signed leads (four). Add scaled lead <=0 flag and negative part min(lead,0) (six). Finally append 28 standardized-input logit contributions, grouped as DINO, SigLIP, L, a, b, edge, coverage. For each head use the original winner and differences from its strongest other candidate under that head. First rival on ties. Check reconstruction with intercept. Require confidence strictly above all unique unfamiliar calibration winners per learned rule, reject primary ties throughout. Report first and rolling, paired changes by fold and angle and retrospective confidence limits with fixed raw gates. A veto may discard genuine hits and detailed inputs can overfit repeated galleries. Targets >=85% accepted correct at measured +/-90 degrees with both errors <1%.

## Results

[Code](consensus.py), [paired outcomes](consensus.csv), [training audit](consensus-fit.csv) and [fixed raw hindsight](consensus-budget.csv). The baseline reproduced. All 21168 training winners per fold were unique. In fold 0, 17 known mistakes counted as negatives. Fold 1 had none. Score and margin reconstruction passed. Every arm retained 66857 first ranks, 61182 eligible genuine wins, 17908/3447136 wrong pair passes, 415/66704 first wrong pairs and zero accepted wrong known IDs.

|Rule|First correct /1408|First unfamiliar /856 and /832|Rolling correct /68112|Rolling unfamiliar /46632 and /45040|Gained / lost hits|Prevented / new false accepts|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Scaled score|1027|15, 4|48359|518, 360|0 / 0|0 / 0|48719|
|Require agreement|1027|15, 4|48359|518, 360|0 / 0|0 / 0|48719|
|Four|958|9, 0|44301|347, 207|136 / 4194|324 / 0|49136|
|Six|957|9, 0|44257|347, 207|136 / 4238|324 / 0|49180|
|34|973|9, 1|45617|301, 253|1465 / 4207|361 / 37|50349|

All 27911 unfamiliar disagreements found in dual gate were already rejected. Consensus added no protection. These two scorers use the same record and differ only in scaling appearance residuals. The 34-input rule reduced rolling unfamiliar accepts to 554 but lost 2742 net correct decisions, including 2301 on pillows. Every learned rule had 9/856 unfamiliar accepts in fold zero first galleries, one above the allowed eight. Even with retrospective confidence calibration the highest result here was 50349/68112. No promotion or fresh validation. Repeated gallery shifts are dependent.
