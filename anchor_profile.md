# Compare two objects through the same 48 references

Two reviewers approved this reference-assisted development comparison. [Relative representations](https://arxiv.org/abs/2209.15430) motivate asking whether two views have similar relationships to fixed anchors. Here use six profiles derived from serialized bytes. The same bank applies to every category, gallery and start. There is no category input.

Repeat [smooth control](cue_ablation.md). Set aside all 48 existing extra reference products (12 per extra category), verify singleton families against every role and pack only their 0/180 views with training means and projections. The shared bank costs 3072 bytes in addition to the shared encoder and scorer. Retain the same 64-byte enrollment and original continuous query comparisons. For additional inputs encode the query temporarily as one 64-byte record.

For query and candidate measure signed bit cosine to each reference for DINO and SigLIP and negative mean log(1+absolute byte difference) for L, a, b and edge over bands valid for all three objects. Discard unsupported references from both sides. Append six Pearson correlations, six mean absolute profile differences or both. Use zero for undefined correlations and empty differences. Verify reference permutation invariance and symmetry. No stored per-item profiles. A 22-item gallery requires 23 times 48 object-reference comparisons before accounting for different band masks.

Refit the smooth scorer and zero-start calibration gates separately. Require baseline parity, 85% accepted correct at +/-90 degrees and below 1% for both absent and raw pair errors. Evaluate original and extra development panels separately, first and rolling galleries. The bank exposes extra categories to the system, so results do not establish independent transfer. Both reviewers expect unstable correlations on plain objects. Profile differences might better capture color and shape than correlation alone.

## Outcome

Rolling counts include repeated queries. The fixed control reproduced, all reference families were singletons and the sample symmetry check with reversed reference order passed.

|Augmentation|Original hits /11088|Absent /10080|Pairs /454608|Extra hits /68112|Absent /251432|Pairs /6961856|
|---|---:|---:|---:|---:|---:|---:|
|None|9218|13|1452|41023|2102|40106|
|Correlation|9401|13|1298|42349|2719|52140|
|Difference|9502|15|1188|43108|3031|36212|
|Both|9517|27|1056|43446|3392|44616|

Both features together gave 85.83% / 0.27% / 0.23% on the original panels but 63.79% / 1.35% / 0.64% on extra panels. Extra first galleries had 497/704 correct and 48/2392 absent accepts. The combined model ranked 53 fewer true objects first, doubled known wrong accepts from 7 to 14 and added 1290 absent accepts including 681 on pillows. Difference alone reduced raw false pairs in every extra category, yet accepted 929 more unfamiliar probes. Lower individual pair error did not imply safer gallery decisions.

No variant qualifies. At least 1104 object-reference comparisons per 22-entry search plus joint mask reductions and the shared 3 KiB bank do not appear justified by these outcomes. No independent or hardware result.

Run [anchor_profile.py](anchor_profile.py) from CameraLab after pose_fold. See [first and rolling results by group and start](anchor-profile.csv).
