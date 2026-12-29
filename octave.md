# Eight bytes for texture at different scales

Two agents reviewed this development study before training. [Manjunath and Ma](https://doi.org/10.1109/34.531803) studied multiscale oriented filters for texture retrieval. Here use simple directional differences of Gaussians on log(gray+20). Reuse the [lag study](lag_profile.md) crops and six training panels. No independent galleries.

Compare unchanged, 192 DINO bits plus eight zero bytes, then fill these bytes with four horizontal and four vertical scale responses. Keep all SigLIP and Lab bytes unchanged. Independently filter masked intensity and mask with 1D Gaussian sigma 1,2,4,8 (radius three sigma), zero padding and divide on foreground. Start with the unfiltered signal. Pool mean absolute differences of successive levels on eroded foreground. Encode 1 + clipped round(50 log(1+100 response)), zero for fewer than eight pixels. Average valid enrollment codes per field and round. Compare log(1+absolute code difference) separately or after averaging axes by scale on each side. Use log(17) if unsupported.

Assert flat-field response, byte count and unchanged fields, audit thin masks, missing and saturated codes. Refit the same smooth scorer and both calibration gates per arm. Reproduce baseline counts, include original and four extra categories at all existing starts, both first and correlated rolling 22-item galleries. Require >=85% correct accepted at measured +/-90 degrees and both absent and raw pair errors <1%. Direction pooling may tolerate viewpoint changes. Separate responses may distinguish stripes but also reflect resampling and visible surface changes.

## Results

Rolling development galleries. All counts include repeated appearances.

|Variant|Original hits /11088|Extra hits /68112|Extra absent accepts /251432|Extra false pairs /6961856|Extra rank first /68112|
|---|---:|---:|---:|---:|---:|
|Control|9218|41023|2102|40106|65030|
|Padding|9236|40929|2084|40326|65019|
|Separate axes|9337|42433|2492|32494|64628|
|Average axes|9351|41833|2392|34232|64965|

Separate axes gained 1504 hits versus padding and 1410 versus the original control. Both texture variants eliminated seven wrong known accepts, but ranked fewer mates first. For separate axes the extra pooled rates were 62.30% recognition, 0.991% absent accepts and 0.467% pair errors. This leaves only 22 absent accepts below the maximum allowed count. First galleries alone gave 499/704 hits and 27/2392 absent accepts (1.13%). Pillows gained 571 hits but 235 extra absent accepts versus the control. Even original rolling recognition peaked at 84.33%. Do not promote either variant.

The first attempt included four obsolete fields before packing and failed on a shape mismatch before either texture model was trained. Removed those fields, asserted eight uint8 inputs, then reran all arms. Control counts reproduced. All 6024 photos had support, 103 flagged thin, zero clips. These are catalog spins, with no new physical or held-out validation.

Run [octave.py](octave.py) after band_grad in CameraLab. See [breakdown](octave.csv) and [support](octave-support.csv).
