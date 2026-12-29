# Which unfamiliar products repeatedly pass the matcher?

Two reviewers approved a descriptive audit. [Doddington et al.](https://www.isca-archive.org/icslp_1998/doddington98_icslp.pdf) motivated checking identity-specific error concentration. Replay the unchanged [azimuth](azimuth.md) smooth scorer on all 387 extra development products. Verify first and rolling parity. Keep both 90-degree directions, four starts, 64 bytes per ID, unique leader, original gates and every case. No fitting, exclusions or relabeling.

Count a directed pair opportunity only when the source is absent and destination present. Check total opportunities equal 22 times absent searches. Report source, destination, directed pair, query hash, distinct starts, exposure and recurrence counts. Group repeats by actual query photo and winning ID. Compare width below half height against [all absent exposures](row_warp.md). For each error compute the same-start true record score outside the gallery. Break its lead over the accepted winner into six signed feature groups, verify their sum and retain actual mean runner score and gap separately. Never change the gallery decision.

Inspect locally the top five directed pairs by accepted count (ties by ascending source then destination), using the most repeated query view (ties by ascending query degrees). Compare probe, mate and wrong enrollment. These selected examples and dependent shifts cannot establish physical duplicates or prevalence.

## Findings

Run [spin_errors.py](spin_errors.py) after azimuth and row_warp from CameraLab. Frozen counts reproduced, all 3096 source hashes verified. [Category counts](spin-errors.csv), [directed pairs](spin-pairs.csv) and [per-photo score decomposition](spin-cues.csv). Gaps use the actual runner-up averaged over the accepted shifts for that photo and winner. Lead is the hypothetical mate score minus the winner score.

The 2102 unfamiliar accepts in 251432 searches came from 48 of 387 sources, 46 distinct winners, 58 directed pairs and 184 distinct query photographs. There were 222 distinct photo-winner combinations. Eighteen directed pairs recurred at all four starts. Thin views accounted for 2/53163 accepts versus 2100/198269 elsewhere. Each of the 251432 searches exposed 22 candidates. Exposure counts in the pair table include all eight views, and only pairs with an error are listed.

| Source to winner | Accepts / opportunities | Photos | Selected query | Observation |
|---|---:|---:|---:|---|
| 5de983cf to 3b5c1332 |176/176|8|0|Pale green pots with different radial motif spacing relative to height|
| 0b5fa9be to e61700d3 |166/176|8|0|Two-tone pots with different bases, highlights and rim appearance|
| 9406fe19 to e00d8a3c |144/144|8|0|Upholstered stools with different seat-to-height and footrest proportions|
| e00d8a3c to 9406fe19 |144/144|8|0|Reverse stool comparison|
| e61700d3 to 0b5fa9be |143/176|7|45|Reverse two-tone pot comparison|

These five directions (three unordered pairs) produced 773/2102 errors. The reverse of the first pair adds another 48. Visual inspection used the selected query and both objects' opposing enrollment views. Highlights can reflect studio lighting. Physical size and identity cannot be inferred from these crops.

The true record would have outscored the accepted wrong record in 1975/2102 errors or 206/222 distinct photo-winner combinations. This is a two-record diagnostic, not a corrected recognition rate. A missing mate is unavailable to the deployed matcher. The visible proportions and surface repeat distances suggest testing consistency of geometry on objects whose enrolled views already look similar. The global error concentration does not resolve the missed genuine matches.
