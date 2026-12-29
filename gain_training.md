# Learning diagonal gains from quarter turns

Two reviewers checked this study. [Feature weighting](https://www.sciencedirect.com/science/article/pii/S0167865517303409) motivates learning the importance of individual coordinates. Our [previous binary optimization](learnbits.md) trained a whole matrix on a different pipeline. Here restrict adaptation to 1536 channel gains shared between gallery and query. Keep 256 DINO signs, 128 SigLIP signs, 16 Lab bytes and the frozen original smooth head, centering and scaler.

After normalized opposing pooling or single query normalization, multiply the Gaussian projection rows by exp(log gain). Use the original [starting angle split](pose_fold.md), either 0 only or all four fitting angles. For each compare a max-only loss and a gap loss. The positive term is softplus of the negative genuine logit. The negative term is softplus of the largest of 39 nonmate logits in the same panel and start, optionally plus half its gap to second inside softplus. Average terms equally over all queries and add 0.1 times mean squared log gain. Gap training can reward raising the runner-up, so inspect both and raw tail errors.

Initialize zero. Use CPU full batch Adam at 0.02 for 60 updates with log gains clipped to [-0.5,0.5]. Use hard signs in forward, derivative of tanh at temperature one. No epoch selection. Verify baseline, sign packing, bit changes and saturation. Recompute original zero-start gates from calibration only and test every extra start plus original zero. No additional stored bytes per object. Shared gains can overfit individual identities. The training surrogate excludes the true object for negative scoring and uses a larger gallery than deployment.

## Results

[All decisions](gain-training.csv) and [training diagnostics](gain-training-fit.csv). The control reproduced the original counts. Packed hard signs matched the optimization forward pass at both endpoints and score differences were below 0.0001. No bit collapsed. The gains changed 10.5 to 12.7 percent of training enrollment bits and 405 to 627 of 1536 gains reached a bound. Two float32 gain vectors occupy 6144 shared bytes or can be folded into the original projection matrices. No extra enrollment fields.

| Loss and training starts | Original hits /11088 | Extra hits /68112 | Extra unfamiliar /251432 | Extra false pairs /6961856 |
|---|---:|---:|---:|---:|
| No change |9218|41023|2102|40106|
| Max 1 |9233|40951|2258|59048|
| Gap 1 |9507|43053|2709|61732|
| Max 4 |8743|38072|1700|57266|
| Gap 4 |9047|40012|1983|60082|

Gap 1 gave the most accepted hits but exceeded the unfamiliar limit overall. It also exceeded the pair limit at 45 and 135 degrees. Its weakest start was 90 with 10012/17028 correct. The weakest Max 1, Max 4 and Gap 4 starts produced 9544, 8879 and 9344 hits respectively. Gap 1 first galleries gave 495/704 hits but 35/2392 unfamiliar accepts. Training with four starts traded recognition for rejection.

At one training start the mean top two nonmate logits fell from -3.34 and -4.84 to -4.29 and -5.63 with the gap objective. The runner did not increase on average but remained higher than the max-only runner at -5.79. The training tail above the original raw gate shrank from 0.363 to 0.069 percent for Gap 1. Extra evaluation raw errors after recalibration increased for all learned variants. Keep the unchanged baseline. This is retrospective development on correlated starts.
