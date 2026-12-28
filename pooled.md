# One 128-bit pooled palette

Two reviewers approved eight ALOI development arms following [Reznik](https://arxiv.org/abs/1008.3597) and [the separate palette study](twins.md). Reproduce enum32-mean. Average opposing probability histograms before square root on the remaining arms. Encode directly by nearest-even rounding at 32 bins and 4 bits or 64 bins and 2 bits. Compare enumerated compositions of L1-normalized roots with 24, 32, 48, 64 or 96 bins. Use largest remainder, lower index first on ties. Maximum totals are 434, 201, 98, 69 and 48 respectively. Store one-based colex rank as unsigned 16-byte little-endian, reserving zero for missing. Verify exact round trips, including extreme compositions, reversal, norm, sparse and zero outcomes.

Use identical setup vocabularies at matched sizes. Keep log BC, 2026 two-way ID30 refits and first calibration gallery with 24 pair allowance and half-gap confidence. Decode normalized roots exclusively from the record, with zero similarity if empty. Keep invalid trials. Report distortion, speed, errors, first and rolling hits. At 96 bins at most 48 can survive. Comparing against two codes changes both pooling order and precision. No reserve data.

## Results

[Runner](pooled.py), [counts](pooled.csv) and [reconstruction checks](pooled-coverage.csv). Run in CameraLab after the separate palette study. The control reproduced. Valid records passed reversal, byte reconstruction and norm checks. One-hot extremes, zero sentinel and uniform tie cases passed. No valid palette vanished. Lost mass is the mean original probability of bins rounded to zero across 417 usable records. Times are single PC batch measurements per record excluding extraction and scoring.

| Encoding | First hits /132 | First unknown /708 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 | Lost mass | Decode us |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two 32 |112|8|15445|907|9592|0.123%|29.7|
| Direct 32 |111|7|15276|817|9152|0.114%|1.7|
| Direct 64 |111|8|15227|1033|10428|13.42%|1.4|
| Enumerated 24 |110|7|15236|852|11484|0%|53.2|
| Enumerated 32 |111|7|15382|857|9108|0.0007%|32.3|
| Enumerated 48 |110|5|15095|810|9372|0.036%|30.7|
| Enumerated 64 |112|9|15319|934|8910|0.218%|35.3|
| Enumerated 96 |112|9|15322|965|9570|1.36%|41.0|

At 32 bins, pooling before enumeration reduced mean squared Hellinger distortion from 0.002995 for two codes to 0.000189. It lost 63 net hits and prevented 50 net unfamiliar accepts. Compared with direct 32 it gained 106 net hits but added 40 unfamiliar accepts. At 96 bins, 5904 of 16715 occupied bins disappeared, and 21 wrong known matches were accepted. No other arm accepted a wrong known match.

All variants missed 85% and exceeded 330 unfamiliar accepts in panel two. Retain separate enumeration as a development reference. Better color reconstruction alone has not resolved identity confusion. No independent validation or hardware speed claim.
