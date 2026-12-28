# Local gallery density from enrolled bytes

Two reviewers approved nine physical development arms. [Local scaling](https://jmlr2020.csail.mit.edu/papers/v13/schnitzer12a.html) motivates checking whether objects similar to many gallery entries match too easily. Unlike [external calibration probes](gallery_cal.md), this proxy uses only the 22 packed entries and shared model.

Freeze [two-way](two_way.md) 2026. Form a symmetric proxy with the fitted linear head. For each DINO, SigLIP and patch block use signed dot product divided by bit count without agreement compensation. Use absolute differences of height, vertical midpoint, mean four-bin shape distance and six appearance channels averaged over two quantiles, all in byte units with the same scaled logarithms. Exclude invalid and self matches. Use maximum or mean of best four, zero for insufficient neighbors. Subtract weight times proxy from each candidate after both external offsets, before ranking. Compare zero with positive and negative 0.125 and 0.25 per neighborhood. No recursion or persistent scores.

Refit first calibration gates separately (24/6116, independent half-gap confidence allowing 2/236). Report zero parity, first and rolling counts, rank changes, unknown winners above versus below gallery median density, and gallery-conditioned pair errors separately from original rates. Do not use evaluation probes for density or thresholds. A positive penalty may suppress real twins, a negative one may reward impostors. The head learned different query features. No reserve use.

## Results

[Runner](density.py) and [counts](density.csv). Run from CameraLab after two-way setup. Original counts reproduced. Reversing gallery order reversed both density summaries on the first calibration and evaluation galleries. A 22-slot gallery adds 231 unordered comparisons per recomputation. Results are computed in temporary arrays. Retaining a per-slot float would exceed the budget.

| Neighbors | Weight | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Rank changes on known probes | Unfamiliar accepts above median / remaining |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1|0|105|7|14375|802|10384|0|347 / 455|
|1|0.125|104|7|14247|913|10926|48|316 / 597|
|1|0.25|103|7|14302|1079|11574|74|313 / 766|
|1|-0.125|106|7|14217|769|10396|92|408 / 361|
|1|-0.25|102|9|14083|869|9175|119|595 / 274|
|4|0.125|103|7|14253|863|9219|39|307 / 556|
|4|0.25|103|7|14096|906|9883|49|275 / 631|
|4|-0.125|105|6|14163|731|11623|63|367 / 364|
|4|-0.25|103|8|14040|821|12362|121|526 / 295|

Only the zero row is gallery-independent for pair decisions (0.404% false pairs). Other rows require the gallery even for the pair cutoff. Above-median counts use that row's neighborhood and valid entries only. Counts are overlapping exposures, not density-specific probabilities.

At weight 0.25 with one neighbor, high-density false accepts fell by 34 while the rest rose by 311. With four neighbors and weight 0.125, correct first ranks rose by 29 but correct accepts fell by 122. The fewest unfamiliar accepts cost 212 correct accepts and introduced seven wrong known accepts. Retain the original. Gallery crowding alone does not resolve calibration transfer here. No reserve evaluation.
