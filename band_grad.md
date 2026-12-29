# Changing the four texture bytes

Two agents reviewed one retrospective experiment after the [feature ablation](cue_ablation.md). [Multiscale texture recognition](https://www.cse.msu.edu/~rossarun/BiometricsTextBook/Papers/Face/Ojala_LBP_PAMI02.pdf) motivates comparing neighbor intensities at multiple distances. We use simple fixed vertical contrasts. An upright camera and roughly vertical rotation axis may preserve vertical texture despite horizontal foreshortening.

Keep original x-Sobel and no-edge controls. Use the exact 448 crop, gray intensities 0 to 255, 5 by 5 square erosion and at least eight eroded pixels per band. For a valid pixel all stencil endpoints lie within the original foreground mask. Let X and Y be absolute 3 by 3 Sobel derivatives divided by four. Compare mean Y, mean hypot(X,Y) divided by square root of two, fraction with Y strictly above 0.1 times max(gray,20), and mean absolute gray difference to neighbors at vertical offsets -2,-1,1,2 weighted equally. Multiply the fraction by 255 and other means by three. Use the original round-to-even, clipping, plus-one coding and zero sentinel. No changes to mask, Lab colors, neural bytes or averaging of opposing views.

Repeat original smooth training and calibration at zero, then all previously tested starts and original groups. Check both control counts and serialized fields. Report saturation and paired outcomes for the same baseline-defined 67 pillows and other 54. Keep overall errors and category failures visible. Upright alignment may not transfer to tilted cameras. This is development only.

## Results

[Run from CameraLab](band_grad.py). [All decisions](band-grad.csv), [paired counts](band-grad-paired.csv), [identity changes](band-grad-changes.csv). Both controls reproduced including gates. The edge arm drops the score inputs. All other changes preserved the other 60 serialized bytes. Across 6024 images, 247 of 24096 bands were missing for every method at identical locations. Counts at maximum code were 2 original, 1 vertical, 0 magnitude, 2 relative and 0 multiscale.

| Texture | Original hits /11088 | Extra hits /68112 | Extra unfamiliar /251432 | Extra pairs /6961856 | Pillow hits /21296 | Rescued /67 | Lost /54 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original |9218|41023|2102|40106|4165|0|0|
| Dropped |9480|43946|2745|76802|4800|15|3|
| Vertical |8919|41253|2034|43472|3383|4|2|
| Magnitude |8901|40550|1816|44792|3936|5|1|
| Relative |9533|45342|4178|48686|5512|13|1|
| Multiscale |8961|41911|1905|43428|3682|5|3|

Relative contrast gained 1850 pillow hits and lost 503, but added 619 unfamiliar accepts while removing just 30. Only one rescued pillow had a hit at each start. Its first extra galleries had 55/2392 unfamiliar accepts. Multiscale had the highest rolling extra recognition among variants below both pooled rolling error limits. It lost 483 net pillow hits and the original groups lost 257 hits. Its first extra galleries also exceeded the unfamiliar limit at 29/2392. None justifies replacing the control. The weak pillow transfer cannot be attributed solely to horizontal edge orientation.
