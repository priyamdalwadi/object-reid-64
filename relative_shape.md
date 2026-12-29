# Relative shape and canonical appearance

Two independent reviews approved these six development arms and the input stress check. [Normalized moments](https://homepages.inf.ed.ac.uk/rbf/CVonline/LOCAL_COPIES/FISHER/MOMINV/) motivate object-relative coordinates. [LOMO](https://arxiv.org/abs/1406.4216) pools horizontally for viewpoint robustness. Here two bytes store a pair of vertical quantiles, with no claim of novelty. [Part alignment](https://arxiv.org/abs/1707.07256) also motivates testing whether a common crop improves comparison.

Only 420 development ALOI IDs. Follow [constant CLS](position_check.md) scoring, including the exact two-view 64-byte layout, asinh 25% maximum, both support corrections and first-gallery calibration per arm. Replace the two bounds fields with constant 128/255 or symmetric foreground row quantiles at 10/90 or 25/75 percent. Use majority mask with raw fallback, pixel centers within its tight box, linear interpolation, empty fallback constant. Average opposing endpoints before rounding as before. No cross-view normalization. Keep original valid flags.

Cross these with original appearance or canonical profile and setup palette inputs. Use native 210-in-224 tight crop with nearest foreground mask, bilinear foreground color normalized by corresponding interpolated mask mass, 3x3 eroded interior and original availability. Fall back to native measurements on insufficient canonical support. Neural inputs remain unchanged. Refit every dependent map, support path, head and threshold. Check control parity, record size, first and rolling errors and identity shifts. Coordinate changes can lose distinguishing cues. Image resampling may alter gradients.

Compare first 32 development fronts before and after integer displacement on padded canvas, 0.75 and 1.25 isotropic resizing, and cropping away the bottom quarter of the foreground box. Report changed quantized shape pairs, profile drift, validity and neural input changes. These are preprocessing checks, not recognition estimates.

## Selection for one independent transfer

Before ETH-80 access choose among canonical arms only. Prefer meeting both rolling false rates strictly below 1%, then highest rolling correct count. If none qualify minimize summed positive excess in rate units then maximize correct. Break ties in order constant, 10, 25. Freeze development fold 0, including setup and gates. No ETH adaptation. No prior holdout access.
