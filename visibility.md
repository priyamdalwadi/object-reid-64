# Does foreground patch count help reject unfamiliar objects?

Two agents reviewed this development protocol. Following [quality-dependent fusion](cue_mix.md), use foreground patch support, associated with errors in [part codes](part_codes.md). This proxy may reflect category or framing.

Use [peer check](peer_check.md) assisted full, including its cross-fitted predictions and 48 disjoint extra reference products for metric training. Compare learned top and gap alone and adding log(1+query patches) on full records. Then use only the first 248 DINO signs with a zero spare byte, repeating both confidence models. Fill the spare byte with the nearest-even mean of the two enrollment counts clipped to 255. Append log(1+decoded count), absolute log difference and product of the two logs to the query model. Keep the identical padded ranking by renormalizing the query on its first 248 projections and ignoring the spare byte for scoring. No other stored fields change.

Use [patch statistics](patch_stats.md) 224 input and 14-pixel foreground rule. Abort for empty masks. Report narrow inputs (width below half height), all categories, first and rolling. Verify full control counts and 64 bytes. Fit confidence standardization on out-of-fold training searches only. Keep calibration confidence above all absent winners per model. Compare original 823 of 411840 raw calibration nonmates with floor(0.0035 times 411840), keeping confidence unchanged. Wider admission may recover eligibility but break pair safety. Count differences might penalize genuine side views. Same 85% and both <1% requirements. No fresh test.

## Findings

The first attempt stopped before scoring because the head builder omitted its return. Restored the return and reran unchanged. Counts were 2 to 223 on the 6024 cached views and 2 to 220 on the 960 extra training angles, with no clipping. Both feature widths yielded 42186 positives of 76800 cross-fitted searches. The full control reproduced and both visibility strata summed to all decisions.

|Confidence inputs|Original hits /11088|Extra hits /68112|Extra absent /251432 at 823|At 1441|
|---|---:|---:|---:|---:|
|Full top and gap|9513|40112|2025|2050|
|Full plus query count|9497|40006|2020|2045|
|Padded top and gap|9500|39996|1981|2006|
|Padded plus query count|9497|39906|2006|2031|
|Both counts and interactions|9453|39740|1927|1943|

Every hit count was identical under both raw limits. Full ranking got 66046 extra winners correct. Relaxing the first gate raised eligible correct from 56289 to 58087 (85.28%), 191 above the 57896 required. Raw false pairs rose from 33286 to 46156 of 6961856 (0.66%). All 1798 newly eligible genuine wins failed final confidence and 25 extra unfamiliar probes passed the two-input model. Achieving 85% with that wider gate would require keeping 57896 of 58087 eligible wins. This is an admission count only.

The shorter projection ranked 66017 first and admitted 56251 or 58026 correct, with 33528 or 45914 raw false pairs. All arms had zero known wrong accepts. At 823, both counts lost 256 correct versus padding while avoiding 54 unfamiliar accepts. Narrow probes accounted for 14 unfamiliar accepts under every 823 variant. First extra galleries yielded 480/704 and 25 or 26/2392 unfamiliar accepts, exceeding 1%. Do not promote these variants.

Run [visibility.py](visibility.py) after peer_check from CameraLab. [Results by start and category](visibility.csv) and [narrow query results](visibility-thin.csv) are dependent development measurements.
