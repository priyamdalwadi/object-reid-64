# Isolated-pixel stress on two shape bytes

Two reviewers approved this ALOI development comparison. [Morphological opening](https://docs.opencv.org/4.9.0/d4/d76/tutorial_js_morphological_ops.html) removes small structures. Test whether that helps our [untrimmed vertical extremes](row_bounds.md) without destroying useful detail. Keep Gaussian 2026 and Eigen 16, original twin palettes, extra endpoint distances, 64-byte records, ID30, first calibration 24 pair and half-gap gates.

For bounds only compare unfiltered masks, all eight-connected components of at least eight pixels, the largest eight-connected component (first row-major foreground pixel breaks ties), one square opening and one majority vote (at least five foreground). Both local operations use 3 by 3 windows with outside pixels zero. For empty output use the input bounds and count fallbacks. Leave the original availability flags unchanged. Refit each clean arm with the same filtering on all roles. Assert clean control parity and count any loss of valid support. Use no independent data.

For each eligible evaluation side probe with foreground starting at row two or lower (zero based), add one foreground pixel at row zero, column 96 before the bounds filter. Keep other probes and all denominators. Freeze calibration, gallery, scorer and all other inputs. Recompute query normalization from the perturbed bounds. Report clean changes relative to raw, paired stress changes relative to each clean arm, both directions and error budgets, mask and byte-equivalent movement. Query coordinates remain continuous. Expect isolated-pixel resistance, but components may discard detached parts and opening can erase thin features. This is a bounds-only diagnostic, not a test of whole-image noise or a live camera.

## Results

Run [clean_bounds.py](clean_bounds.py) from CameraLab after row bounds. [All paired changes](clean-bounds.csv), [geometry quality](clean-bounds-quality.csv). Both controls reproduced. Clean comparisons are against the corresponding raw baseline. Stress comparisons are against the same method on clean probes.

806 of 836 valid side probes allowed injection above the object. The remaining 30 and four invalid probes stayed unchanged. Every injection changed the unfiltered upper bound by at least two pixels (mean 54.64, maximum 115). Raw Gaussian hits fell from 15737 to 6021 and raw Eigen hits fell from 15588 to 5407. All four filters prevented every induced bound change and yielded identical clean and stressed scores. No usable mask required fallback. Out of 1673 valid clean views, area filtering changed one set of bounds, largest component 122, opening 449 and majority 192. A change alone does not establish whether real detail was lost.

| Encoder | Clean filter | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Wrong known |
|---|---|---:|---:|---:|---:|---:|---:|
| Gaussian | Raw |115|14|15737|1385|9526|29|
| Gaussian | Area 8 |115|14|15737|1385|9526|29|
| Gaussian | Largest |110|9|15585|1218|9240|15|
| Gaussian | Opening |114|16|15794|1446|9834|29|
| Gaussian | Majority |114|16|15680|1395|9570|29|
| Eigen | Raw |113|6|15588|893|9086|15|
| Eigen | Area 8 |113|6|15588|893|9086|15|
| Eigen | Largest |110|6|15612|1162|10296|15|
| Eigen | Opening |112|7|15605|901|9482|0|
| Eigen | Majority |113|6|15636|884|9284|15|

Eigen majority gained 73 correct accepts and lost 25, with 14 added and 23 removed unfamiliar accepts. It cleared the pooled first galleries but missed the rolling target by 72 hits. Unfamiliar counts were 393, 76 and 415 per 33040. Two panels failed. Only Eigen opening had zero wrong known accepts. The stress result is specific to one isolated pixel affecting two bounds under supplied masks. Overlapping galleries are dependent. No reserve use.
