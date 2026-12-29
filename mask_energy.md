# How much of the discarded signal is specific to a pair?

Two reviewers approved this development test. [Ternary quantization](https://arxiv.org/abs/1612.01064) motivates studying sparsity separately. Our application compresses object representations. Repeat the [strongest-magnitude ternary records](trit.md) with unchanged 64 bytes. Keep the assisted metric, all angles, training and calibration roles, original and extra galleries, and the same first and rolling reporting. Fit each smooth score and 823-pair and zero-unfamiliar calibration gates separately.

For each neural branch use d = omitted count / width, E = sum of squares on omitted coordinates of a unit projected query. Verify query norms and zero E with no omissions. Repeat no additional features and E, then compare d only, E-d, E and d together, or E/(d+1/width). Also compare fixed omissions of exactly 10%, 25% or 50% per branch with and without E. Keep strongest absolute enrollment means, lower indices first for ties. No query access for masking. Track true and wrong E-d, low-density ratios and identical records across matched variants.

Report retrospective limits at strict <1% raw pair error alone and with the fixed top plus half gap formula at strict <1% absent accepts after that raw floor. Keep ties and denominators. Do not use hindsight thresholds for deployment. Reviewers expect moderate masking to beat 50% and ratios to amplify sparse-mask noise. Require >=85% accepted correct at catalog +/-90 degrees and both errors under 1%. No independent validation.

## Findings

A missing loop caused a syntax error before the first run. Restored the branch loop and ran all variants. Both controls reproduced, including cutoffs. Record identity, norms and round trips passed. Rolling counts are dependent. Diagnostic hits use evaluation labels for thresholds and are not validation results.

|Mask and extra inputs|Original hits /11088|Extra hits /68112|Extra absent /251432|Extra pairs /6961856|Extra diagnostic hits|
|---|---:|---:|---:|---:|---:|
|Adaptive none|8849|37019|1141|30030|43558|
|Adaptive E|9424|39268|1576|27082|43428|
|Adaptive d|8807|36632|1080|30206|43932|
|Adaptive E-d|8697|35062|920|28204|44752|
|Adaptive E and d|9211|36826|1027|28358|45039|
|Adaptive ratio|9544|39755|1773|24442|43665|
|10% none|9001|38340|1479|31328|42192|
|10% E|9556|40008|1911|22484|42786|
|25% none|9337|39863|1699|29854|42345|
|25% E|9624|39895|1838|22088|43173|
|50% none|9061|37727|1292|27522|43306|
|50% E|9219|37650|1540|23782|42861|

Fixed 10% plus energy attained 86.18% original and 58.74% extra. Extra first galleries reached 469/704 correct with 26/2392 absent accepts (1.09%). Adaptive E and d jointly improved retrospective hits by 1611 over E alone, but lost 2442 under actual calibration. Neither changing density alone nor using more dimensions guarantees improvement. Adaptive ratios peaked at 6.91 and 7.34 on extra DINO and SigLIP, both among records with at most two omissions. Across the 16 equally weighted extra category/start cells the adaptive E-d means for genuine versus wrong were -0.073 versus -0.026 for DINO and -0.078 versus -0.016 for SigLIP. Mean differences leave substantial tail errors. No promotion.

Run [mask_energy.py](mask_energy.py) after trit in CameraLab. [Calibrated counts](mask-energy.csv), [retrospective comparison](mask-energy-budget.csv), [energy audit](mask-energy-signals.csv).
