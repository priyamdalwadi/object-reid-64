# Does a side view resemble a mixture of the two enrolled faces?

Two reviewers approved this development study. [Nearest feature lines](https://pubmed.ncbi.nlm.nih.gov/18252542/) motivate fitting one bounded coordinate per candidate. Unlike [seam matching](seam.md), compare whole rows without requiring a visible boundary. One mixture must explain all four bands and all four channels simultaneously.

Repeat the [domain metric blend](domain_metric.md) with identical two-fold training, 22-entry galleries, recalibrated gates, controls and retrospective diagnostics. Compare full 256 DINO signs, 192 signs with eight zero padding bytes, and two uses of those bytes. Keep 128 SigLIP signs and all 16 pooled Lab and edge bytes. Encode half the difference of opposing profiles, zero where either band is missing. Use nearest magnitude among 0,1,2,4,8,16,32,64 with ties toward zero. Set the first nonzero quantized direction positive by flipping the entire vector when needed. Pack sign and magnitude index, even field high nibble. Check swap invariance and saturation.

Decode only from 64 bytes. Add the difference times 0, +0.25, -0.25, +0.5, -0.5, +0.75, -0.75, +1, -1 to the midpoint. Clip valid fields to 1..255 and retain pooled support. Choose lowest summed mean log(1+absolute difference) with first on ties. Replace 12 appearance inputs with the chosen statistics or retain midpoint inputs and append four signed mean distance reductions and absolute coefficient. Report endpoint frequency and total gains separately for mates and nonmates. Both reviewers expect flexible matching to also benefit lookalikes. Targets stay >=85% accepted at measured +/-90 degrees and both errors <1%. No independent test.

## Findings

[Implementation](segment.py), [counts](segment.csv), [mix choices](segment-choices.csv), [retrospective budgets](segment-budget.csv). Full control matched. Nibbles round-tripped, swapped records matched and zero coefficient reproduced the original 12 inputs. Of 1548 evaluation records across starts, 27 of 24768 half-differences exceeded 64 and 100 of 6192 bands lacked two supported faces. Support counts are repeated across the two roles in the choices file.

|Arm|First correct /1408|First unfamiliar /1688|First pairs /66704|Rolling correct /68112|Rank one|Eligible|Unfamiliar /91672|False pairs /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Full|855|9|385|39347|66185|57488|463|15708|0|45816|
|Pad|857|10|382|39409|66127|57630|471|15510|0|45684|
|Replace|914|11|415|41878|66857|61182|545|17908|0|47205|
|Append|887|22|628|41489|65619|60942|1092|28930|128|39083|

Across unshifted comparison matrices the mean summed log distance improvement was 0.510 for 3096 true pairs and 0.269 for 156688 nonmates. Endpoints won 1447/3096 genuine comparisons versus 108120/156688 nonmates. This suggests testing a penalty for extreme mixtures. A selected coefficient does not establish the physical fraction visible.

Replacement gained 1023 fixture, 780 pillow, 167 planter and 561 stool accepts over full. Combined unfamiliar errors were under 1%, but first galleries in fold 0 had 11/856 versus 0/832 in fold 1. Rolling errors were 338/46632 and 207/45040 respectively. Even with hindsight thresholds this rule reached only 47205/68112. Keep replacement for development. No independent validation or claim of meeting the targets.
