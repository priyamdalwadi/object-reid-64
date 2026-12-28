# Learning binary features from quarter turns

The [earlier contrastive experiment](pairs90.md) trained a residual embedding on ALOI quartets. The [catalog tail study](tail_fit.py) changed the verifier only. Here train the sign projections themselves on the ABO development set. [Asymmetric sign projections](https://arxiv.org/abs/1805.00533) motivate continuous queries, and [partial AUC optimization](https://proceedings.neurips.cc/paper_files/paper/2022/file/ca7998666c2e53cc1e882b7268414d8a-Paper-Conference.pdf) motivates treating high-scoring wrong pairs separately. These are adaptations. Two agents reviewed before training.

Freeze the [shape model inputs](bitloss.md), setup transforms, centers, 32 auxiliary bytes including both cosines and 160/96 neural bits. Compare unchanged Gaussian projection with two training losses. Every fit starts at the exact 2026 Gaussian prefixes. Add zero-initialized residuals, Adam at 0.01 for 40 full-batch updates without weight decay. Project each residual onto a ball of radius 20% of its branch's original Frobenius norm after each update. No epoch selection. Use float32, unit projected queries and sign enrollment, ties positive. Straight-through derivative of tanh on unnormalized enrollment projection. Apply the same decoded compensation and clipping. Use the mean of both neural similarities.

Use every nonreference ID of the training categories once as a front/back template and both side probes, including objects absent in original galleries. Every other ID in the same panel is a wrong match. No repeated shift weighting. Equal category weight and equal panels within category. Compare row cross entropy with temperature 0.07 and a tail objective. For each panel take the lowest 10% of genuine scores and highest 1% of wrong scores (round sizes up, stable row-major ties). Average softplus((0.25 - genuine)/0.07) and softplus((wrong - 0.25)/0.07) with equal class weight. This surrogate may fail to predict unfamiliar acceptance.

Keep original gallery pair-head fitting and nested thresholds as in hue.py. When A is outer test and B inner calibration, project B with maps trained without A and B. Fit that head on C examples projected without A, B and C. For the outer head project C without A and C, and score A with maps excluding A. No training on evaluation identities or their shifts in their own fold. Report original and all overlapping shifts. Require zero-step baseline parity, 64-byte binary inference, bit balance, movement, clipping, scores, and no independent test use.

[Run learnbits.py](learnbits.py) from CameraLab after the shape study. [Summary](learnbits-summary.csv), [shifts](learnbits-shifts.csv), [projection fits](learnbits-training.csv), [bit statistics](learnbits-audit.csv). CUDA training used an RTX 2080 Ti. All 22 fixed summaries matched, with exact initial bit parity. The two deployed float32 projections total 786432 shared bytes, replacing the baseline prefix matrices. Only the 64-byte record is retained per enrollment.

| Training | First correct /440 | First unfamiliar /827 | Correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Rank /46068 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed |352|9|35223|725|7649|45713|
| Cross entropy |343|10|34157|659|7359|45709|
| Tail |341|9|34198|664|6839|45723|

Across 92 nested maps per objective, average cross entropy fell from 0.495 to 0.049 and tail loss from 2.836 to 0.506. Comparing outer maps against their initial codes across 20 panel-branch combinations, mean bit changes were 11.9% and 14.9% respectively. No bit was constant across a panel, no score clipped and mean sign densities were near 0.5. Training improved its own loss but neither variant improved correct acceptance. The two objectives have different units. All shifts remain correlated.

## How much does each group contribute?

Two reviewers approved this follow-up on the original, fixed Gaussian shape configuration. [Score normalization for multimodal fusion](https://doi.org/10.1016/j.patcog.2005.01.012) motivates examining group weights. Refit heads for only the two compensated neural channels or only the seven profile and shape channels, excluding inactive columns. Keep the same record with 34 and 28 active bytes respectively. Compare to joint logistic and the same joint model with both standardized neural contributions multiplied by 0.5, 2 or 4, retaining the standardized intercept and other weights. Recompute rankings, raw and half-gap thresholds inside the same category folds using each rule, with no reassignment or tie breaking. Verify 1x parity. Report original and all shifts, score quantiles, ties, both errors and a separate hindsight shared sum ceiling. This is an exploratory sensitivity test and cannot diagnose a webcam result.

[Run cueweight.py](cueweight.py) after the shape study. [Panel counts](cueweight-summary.csv), [shifts](cueweight-shifts.csv), [score percentiles](cueweight-scores.csv), [hindsight](cueweight-hindsight.csv). All 22 joint control summaries matched. No ties occurred.

| Model | First correct /440 | First unfamiliar /827 | Correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Rank /46068 | Shared sum hindsight correct /46068 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint |352|9|35223|725|7649|45713|36488|
| Neural only |259|6|26148|629|5938|45258|29800|
| Profile and shape only |289|9|27662|723|7181|44322|30036|
| Half neural |338|9|33084|801|7275|45532|34805|
| Double neural |338|9|33763|627|7423|45702|37641|
| Fourfold neural |345|8|34332|602|6435|45601|37891|

Neither group alone was competitive. On pillows the neural head accepted only 213/5324 correctly despite 4890 first ranks. The joint model reached 1363 correct on that panel. Fourfold weighting reduced pooled errors but lost 891 correct hits. Even its hindsight threshold choice did not reach the required 39158 correct. Hindsight chooses one common pair of cutoffs after seeing evaluation labels. It cannot be deployed from these observations. All categories remain development data. Neither new projection training nor fixed reweighting justified changing the baseline.
