# Learning the four agreement levels

Both reviewers approved this development study. Following [Wang and Song](https://pmc.ncbi.nlm.nih.gov/articles/PMC5148156/), use dynamic programming to minimize squared error for four scalar levels. Compare against [uniform](coarse.md) at fixed 64 bytes. Reproduce native, padded and all three shape controls on PP16 and GP16, then repeat the four low precision arms with learned levels. Same majority geometry, two-way offsets, ID30, 24 pair and half-gap gates, same first and rolling evaluation. No reserve access.

Use the same post-floor divisors derived from original agreement bytes. Fit separately by neural branch within each map using one valid opposing enrollment per fitting identity (96 cross-fit or 128 final before validity checks). No held, setup or calibration identities in the sample. The fitting map itself was estimated on those same fitting objects, so the learned distribution may shift. Weight sorted unique values by multiplicity, prefer lowest split index on ties. With fewer than four distinct values repeat the largest center. Store eight shared float32 levels (32 bytes per deployed fit). Assign nearest stored value with lower index on ties. Use the same levels for all support and scoring paths within the fold. Retain zero records for unavailable enrollments.

Verify DP on small cases, 16-bit round trips, original counts, identical masks and disjoint roles. Report level usage, saturation, evaluation enrollment divisor and reciprocal error, flagged lookalikes, both error budgets, paired changes and direction. A better average divisor need not improve recognition near the threshold.

## Results

Run [levels.py](levels.py) from CameraLab after coarse. [Outcomes](levels.csv) and [diagnostics](levels-quality.csv). Exhaustive small partitions matched the optimum. All ten earlier outcomes reproduced, with identical eligibility, fold separation checks and exact packing. Paired changes in the CSV use native controls.

| Code | Shape | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Wrong known |
|---|---|---:|---:|---:|---:|---:|---:|
|PP16|pad|113|7|15681|1025|10120|15|
|PP16|relative|113|8|15684|1058|9658|15|
|PP16|region|113|10|15763|1148|9966|15|
|PP16|absolute|115|9|15778|1123|9196|15|
|GP16|pad|114|9|15820|1098|10450|0|
|GP16|relative|114|10|15827|1097|10626|0|
|GP16|region|114|16|15901|1493|10318|14|
|GP16|absolute|114|16|15878|1431|10010|14|

Usage from 417 valid enrollments was 237/82/52/46 for DINO and 153/106/74/84 for SigLIP. Equal-panel mean squared divisor error fell from 0.001688 to 0.001489 and 0.001691 to 0.000805 respectively. Reciprocal error rose slightly from 0.002197 to 0.002203 on DINO and fell from 0.002234 to 0.001235 on SigLIP. No saturation in learned padded arms. DINO's lowest centers ranged from 0.953 to 0.978.

Learned padding gained 347 and 453 hits over uniform padding for PP16 and GP16 but added 232 and 162 unfamiliar accepts. Every new arm exceeded 991. GP16 relative had zero wrong known accepts, 946 flagged and 151 other unfamiliar accepts. No new default. The levels may concentrate too high because their map saw the same objects during fitting.
