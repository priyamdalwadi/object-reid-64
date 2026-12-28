# More colors or more precise frequencies?

Two reviewers approved a development study following [color clustering for retrieval](https://mcl.usc.edu/wp-content/uploads/2014/01/1998-09-A-new-approach-to-image-retrieval-with-multiresolution-color-clustering.pdf) and our [chromatic palette](palette.md). Use that study's L0 nearest assignment and all three ALOI development panels, seed 2026, two-way ID30 and first-gallery 24 pair allowance and half-gap confidence. No reserve access.

Cross 16, 24, 32, 48 bins with setup only or expanded training. The original setup 24 is the reproduction control. Keep zero L, first center on ties, ten Lloyd starts. Sample 256 pixels per setup view as before. In expanded training append 32 pixels per usable view of 96 training IDs per cross-fit fold excluding all 32 held objects, then 128 training IDs in the final fit. Use the same RNG stream after setup sampling, replacement only for sparse masks. This changes relative mass as well as coverage. Only the final centers serve both reference paths, calibration and evaluation.

Quantize square root of the mean of opposing frequencies to nearest even over 6, 4, 3 or 2 bits respectively. Pack exactly 96 bits, most significant bit first, check decoded digits and normalize. Score an empty decoded vector as zero similarity without removing the trial. Report valid enrollment occupancy and zero counts, skipped views, shared costs, errors and correct accepts. Coarse coding may erase diffuse colors, especially at 48 bins. No model selection on independent data.

## Development results

[Runner](binning.py), [counts](binning.csv) and [fold audit](binning-fit.csv). Run from CameraLab with the palette inputs. Original 24-bin counts reproduced exactly. The four field widths round-tripped in the 64-byte records. All arms had 417 valid enrollments. No valid histogram vanished, including cross-fit records. At 48 bins only about seven bins per valid record survived on average. Centers require 384, 576, 768 or 1152 shared bytes per model. A temporary lookup table during extraction is unnecessary at inference. Expanded fits skipped seven unusable fitting views across the three final models. Windows joblib fell back to logical CPU detection.

| Palette | Bins | First hits /132 | First unknown /708 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 | Nonzero digits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Setup |16|111|8|15167|1083|11022|3741|
| Setup |24|110|9|15235|1066|11264|4529|
| Setup |32|113|10|15321|1187|11110|4605|
| Setup |48|111|8|15250|1106|11616|3107|
| Expanded |16|113|8|15088|1093|10912|3521|
| Expanded |24|113|9|15364|1184|9790|4248|
| Expanded |32|112|8|15273|1159|10384|4199|
| Expanded |48|109|7|15032|877|11154|2992|

Expanded 24 gained 129 hits but added 118 unfamiliar accepts against setup 24. Setup 32 also accepted 15 wrong known matches, all other arms had zero. Expanded 48 alone cleared both pooled rolling error budgets. It still failed one panel with 430/33040 unfamiliar accepts. Its 15032 correct accepts fall 676 short. No arm passed all first or rolling targets. The richer training set did not consistently improve transfer. All shifts reuse identities. No independent validation.
