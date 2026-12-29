# Relative shape and canonical appearance

Two independent reviews approved these six development arms and the input stress check. [Normalized moments](https://homepages.inf.ed.ac.uk/rbf/CVonline/LOCAL_COPIES/FISHER/MOMINV/) motivate object-relative coordinates. [LOMO](https://arxiv.org/abs/1406.4216) pools horizontally for viewpoint robustness. Here two bytes store a pair of vertical quantiles, with no claim of novelty. [Part alignment](https://arxiv.org/abs/1707.07256) also motivates testing whether a common crop improves comparison.

Only 420 development ALOI IDs. Follow [constant CLS](position_check.md) scoring, including the exact two-view 64-byte layout, asinh 25% maximum, both support corrections and first-gallery calibration per arm. Replace the two bounds fields with constant 128/255 or symmetric foreground row quantiles at 10/90 or 25/75 percent. Use majority mask with raw fallback, pixel centers within its tight box, linear interpolation, empty fallback constant. Average opposing endpoints before rounding as before. No cross-view normalization. Keep original valid flags.

Cross these with original appearance or canonical profile and setup palette inputs. Use native 210-in-224 tight crop with nearest foreground mask, bilinear foreground color normalized by corresponding interpolated mask mass, 3x3 eroded interior and original availability. Fall back to native measurements on insufficient canonical support. Neural inputs remain unchanged. Refit every dependent map, support path, head and threshold. Check control parity, record size, first and rolling errors and identity shifts. Coordinate changes can lose distinguishing cues. Image resampling may alter gradients.

Compare first 32 development fronts before and after integer displacement on padded canvas, 0.75 and 1.25 isotropic resizing, and cropping away the bottom quarter of the foreground box. Report changed quantized shape pairs, profile drift, validity and neural input changes. These are preprocessing checks, not recognition estimates.

## Selection for one independent transfer

Before ETH-80 access choose among canonical arms only. Prefer meeting both rolling false rates strictly below 1%, then highest rolling correct count. If none qualify minimize summed positive excess in rate units then maximize correct. Break ties in order constant, 10, 25. Freeze development fold 0, including setup and gates. No ETH adaptation. No prior holdout access.

## Development results

[Run relative_shape.py](relative_shape.py) from CameraLab after the prior caches. [All counts](relative-shape.csv) and [input stress](relative-stress.csv). Native constant parity and size checks passed. No canonical fallback. Across the 32 padded translations neither shape pair, profile, validity nor native neural input changed. Reducing and enlarging changed the 10/90 code in 31 cases each, and the quartile code in 31 and 32 cases. All 32 resampled neural inputs changed. Mean profile differences were 2.86 and 1.22 byte levels. Clipping changed both codes in all cases. These checks do not establish invariance to new viewpoints, capture distance or lighting.

| Appearance | Quantile | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---:|---:|---:|---:|---:|---:|
| Native | Off |93|5|12840|808|12694|
| Native |10|93|6|12942|1112|11946|
| Native |25|99|8|13796|1215|12584|
| Canonical | Off |96|5|12973|1140|13530|
| Canonical |10|92|8|13020|1411|13156|
| Canonical |25|97|8|13447|1205|12870|

All missed recognition. Native quartiles recovered 956 net hits at the expense of 407 additional unfamiliar accepts. No canonical variant stayed below 1% unfamiliar, so the locked fallback picks canonical constant. Its redundant bytes remain allocated. The earlier independent validation is unchanged.
