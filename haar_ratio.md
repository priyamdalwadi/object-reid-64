# Four bytes for the balance of fine and coarse color texture

[Multiscale texture retrieval](https://www.sciencedirect.com/science/article/pii/S0923596500000163) and the [previous edge ablation](cue_ablation.md) motivate a compact ratio of Haar responses. Both reviewers approved before extraction. Compare original [excluded type](category_drop.md) scores with the following replacement on the same development splits, including all eight model refits, original grouped calibration and [hindsight limits](excluded_odds.md). Keep 64 bytes, enrollment from two opposing views, first and rolling 22-object searches, >=85% accepted at catalog +/-90 and both error rates below 1%. No holdout.

Within each of four original upright bands use every 2x2 and 8x8 window completely within eroded foreground. For each scale take mean absolute difference between half-window means across both axes, three OpenCV Lab channels and all valid windows. Replace horizontal edge with 1 plus round-to-even of 254 times (3 + clipped log2((fine+1)/(coarse+1))) / 6, clipping to [-3,3]. Unsupported valid bands use neutral 128. Invalid bands remain zero. Keep original mean and signed half-difference packing. Verify neural, aspect and Lab mean bytes and decoded Lab steps up to a common sign because canonical sign may change. Count saturation, unsupported bands and clipping of opposing differences. Test accuracy may suffer from resizing artifacts and loss of contrast amplitude. Cache only locally.

## Results

Run haar_extract.py then haar_ratio.py from CameraLab after neighbor_cache.py. All control counts reproduced, and the unchanged fields passed byte and sign checks. [Paired counts](haar-ratio.csv) and [hindsight limits](haar-ratio-bounds.csv) use w=0 for original and w=1 for Haar. The [support audit](haar-support.csv) covers 6984 images. Neutral substitutions occurred in 368/3545 thin and 570/24133 wider valid bands. No ratios or opposing texture steps clipped. Only six pillow bands needed neutral substitution.

|Fingerprint|First correct /1408|First unfamiliar /1688|First pairs /66704|Rolling correct /68112|Unfamiliar /91672|Pairs /3447136|Wrong known|Hindsight local / relaxed|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Original|1175|48|181|56141|2987|7876|145|52885 / 52885|
|Haar|1142|45|147|54373|2376|7414|147|52476 / 52477|

Reject this replacement. It prevented 976 unfamiliar accepts and added 365, but gained only 551 correct decisions while losing 2319. Pillow unfamiliar accepts fell by 634 and correct matches by 1327. All four categories lost correct matches. The true leader still ranked first 66122 times, but only 55610 cleared the raw cutoff. Even the label-aware two-cutoff upper bound ignoring pair costs fell short of 57896 hits at the strict pooled unfamiliar budget of 916. First-gallery hindsight gave at most 1159/1408, also below target. Repeated searches share images. No independent inference or hardware claim.
