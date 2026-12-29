# Where do the additional GP16 errors come from?

Two reviewers approved this ALOI development study. [Score normalization](https://doi.org/10.1016/j.patcog.2005.01.012) motivates checking whether calibration thresholds transfer across [PP16 and GP16](mixed_codec.md). Use the same majority geometry, palette and roles. Compare the native decisions by ordered source, target and direction, with opportunity counts. Separate changed winners, newly accepted probes, removed accepts and accepted probes with different winners. Record paired changes and concentration. Do not exclude any pairs.

Fit each codec and its first calibration gates (24, half-gap) as before. For each fixed recipient compare native gates to the donor gates directly and their midpoint, plus aligned donor gates and their midpoint. Align separately using recipient mean plus recipient population SD times standardized donor cutoff. Compute statistics on all 140 calibration shifts with common valid nonmate pairs for the raw floor and common unique unfamiliar winners with two usable candidates before any gate for confidence. Use native cutoff for degenerate or nonfinite scales. Check identity mapping and unchanged ranks. Keep ties rejected, all denominators and both directions. Report calibration exceedances, first and rolling outcomes, including panel failures. No choice by test performance.

Only calibration requires two codecs. At evaluation each object has a single 64-byte enrollment. Suspect that a few extreme calibration scores may lower the threshold for a whole group. Equalizing mean and SD need not align tails. Shifts repeat objects and do not increase the independent sample size. No reserve.

## Results

Run [gate_transfer.py](gate_transfer.py) from CameraLab after mixed codec. [Calibration and evaluation counts](gate-transfer.csv), [ordered confusions](gate-transfer-pairs.csv), [winner and decision changes](gate-transfer-switches.csv). Native cutoffs and counts reproduced. Common usable confidence exposures were 33040, 32922 and 32686, identical for both methods in each calibration panel. Self-alignment and rank checks passed.

PP16 accepted 884 unfamiliar probes and GP16 accepted 1067. Of these 743 were shared. GP16 added 324 and removed 141. The winner index changed on 12648 of 99120 exposures, all rejected by both methods. On every exposure accepted by either, both identified the same candidate. Scores and thresholds both changed, so this does not attribute the entire difference to gates.

GP16 had 72 distinct ordered false matches versus 61 for PP16. In panel 0 the five most frequent GP16 pairs accounted for 220/653 accepts. The five largest net increases contributed 129 of the net 260 extra accepts there. Slot 119 to 15 went from 0 to 44, failing every opportunity in both directions. Even eliminating those 44 errors alone would leave 1023 versus a maximum 991. Exposure counts reflect repeated galleries. No pairs were removed.

| Recipient | Thresholds | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Wrong known |
|---|---|---:|---:|---:|---:|---:|---:|
| PP16 | Native |113|6|15636|884|9284|15|
| PP16 | Direct |113|12|15787|1157|10714|15|
| PP16 | Direct midpoint |113|9|15735|1029|9878|15|
| PP16 | Aligned |113|12|15739|1090|11132|15|
| PP16 | Aligned midpoint |113|9|15716|1011|10142|15|
| GP16 | Native |113|13|15815|1067|10494|15|
| GP16 | Direct |112|8|15586|779|9020|0|
| GP16 | Direct midpoint |113|10|15661|920|9680|0|
| GP16 | Aligned |112|9|15596|839|8778|0|
| GP16 | Aligned midpoint |113|11|15671|937|9504|0|

GP16 direct reduced unfamiliar accepts by 288 net at a cost of 229 correct accepts. The aligned midpoint for GP16 missed 37 hits and exceeded first-gallery unfamiliar allowance by four. PP16 aligned midpoint met rolling recall but exceeded the unfamiliar allowance by 20. All settings exceeded 330 unfamiliar accepts in panels 0 and 2. On first calibration galleries PP16 transfers gave 9 or 10 unfamiliar accepts and GP16 transfers gave 7, versus 6 with native gates. No operating point passed. Further global threshold interpolation risks fitting the repeated evaluation galleries. No default change or independent test.
