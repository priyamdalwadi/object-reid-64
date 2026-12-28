# Signed color and local texture

The previous chroma magnitude loses hue direction. [MPEG-7 color and texture descriptors](https://www.ee.columbia.edu/~sfchang/course/spr/papers/MPEG-7colortexture.pdf) and [texture recognition](https://robots.ox.ac.uk/~vgg/publications/2004/Varma04a/) motivate separate color and scale cues. These features are a simple adaptation, with no novelty claim.

Two agents approved this development experiment on all [rotating galleries](rotation.md). Keep all 1047 identities, only front and back for enrollment, single side queries. Repeat uniform pair training and nested 0.2% raw and 1% unfamiliar calibration from brand.py. Compare full 48 neural plus 16 quantile control, fixed prefixes 20 DINO and 12 SigLIP bytes plus 16 original quantiles, then add 8 bytes of signed color, 8 of texture, or both. Normalize neural blocks for actual widths. Zero pad to 64, exclude unused columns from scoring. Effective contents 64/48/56/56/64 bytes. Predict improved unfamiliar rejection on color variants but risk losing useful neural information.

Use the distribution crop and mask. Four midpoint quantiles per channel. OpenCV RGB to uint8 Lab a and b with their existing 128 offset, then absolute gray residual from mask-normalized Gaussian smoothing with sigma 1 and 4, scaled by 48 log1p. Round and clamp 0..254 plus 1. Below eight valid pixels use missing zero and ignore missing views when averaging opposing codes. Average and round before packing. Compare log1p of mean absolute quantile discrepancies per channel, zero if unavailable. Report coverage, counts by panel, original and correlated shifts. Require full control count parity. No holdout access.

The constant-channel assertion halted the first run at contrast-only. The original validity check used the first color slot, deliberately padded to zero in that arm. Two agents reviewed the fix before rerunning. Check for any populated record slot, enforce zero inactive slots and all-positive or all-missing active codes. Zero contrast encodes as one. Check the previous masks where applicable, original full control counts per shift and the logged pooled counts of all three completed arms before continuing. Only aggregate outputs survived the interruption for short and color. No other protocol changes.

[Per-shift results](signed-shifts.csv) and [summary](signed-summary.csv). Run signed_extract.py then signed.py from CameraLab with the rotation caches. All 4188 images had valid foreground profiles and at least one nonzero quantized residual above the reserved offset. Full count parity on all shifts and exact parity for all logged pooled counts. No rerun changes to settings.

| Layout | First correct /440 | First unknown /827 | All correct /46068 | Unknown /89509 | False pairs /2936626 | Passing shifts /1047 |
|---|---:|---:|---:|---:|---:|---:|
| Full |306|4|29864|531|3469|92|
| Short |304|4|29636|518|3465|90|
| Color |313|5|30665|468|3495|177|
| Contrast |304|5|30060|454|3365|121|
| Both |310|6|30663|449|3695|177|

Color improved correct acceptance by 1029 trials vs short. It had 50 fewer unfamiliar accepts, but 30 more passing wrong pairs. Only 985/5324 pillow trials were correct and accepted. Stools admitted 122/3015 unfamiliar queries. Correlated development results only.

## Transfer to original gallery training

Two reviewers approved one development follow-up on the same shifts. Return to rotation.py original first-gallery training with refits and gates within held-category folds. No shifted data for calibration. Compare full, short and short with color, 40 neural bytes with zero padding or color. The middle width uses 208 DINO and 112 SigLIP prefix bits, then the same 16 quantile bytes, then 8 signed a,b bytes or zeros. Short versions keep the previous spare zeros. Verify 64-byte decoding, full count parity and shared color inputs. Report original and rotated counts, paired rescues and losses for each width. Expect the intermediate width may retain the improvement over truncated signs. This is a different calibration from the preceding table.

[Implementation](hue.py), [summary](hue-summary.csv), [shifts](hue-shifts.csv) and [paired changes](hue-changes.csv). Run hue.py after signed_extract.py. Full matched all earlier shift counts and the previous thresholds within 1e-6. Color channel values matched across widths.

| Neural bytes and addition | First correct /440 | First unknown /827 | All correct /46068 | Unknown /89509 | False pairs /2936626 | Passing shifts /1047 |
|---|---:|---:|---:|---:|---:|---:|
| 48 |336|8|33205|707|7638|139|
| 32 |342|10|33569|770|7373|143|
| 32 + color |337|9|33600|705|7246|190|
| 40 |335|8|33104|694|7867|136|
| 40 + color |332|8|33411|701|7571|190|

At 32 neural bytes color rescued 792 correct decisions and lost 761. It prevented 148 false accepts but introduced 83. At 40 neural bytes the analogous counts were 931, 624, 101 and 108. The 32 + color arm reached 72.94% correct, 0.788% unfamiliar and 0.247% wrong pairs pooled. It exceeded the unfamiliar limit on the original galleries. Pillows remained especially difficult at 1398/5324 correct despite 5180 first ranks and 207/11979 unfamiliar accepts. No evidence of a general solution. These shifts heavily overlap.
