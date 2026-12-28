# Orientation sensitivity

Two agents reviewed this developmental study. [FlipReID](https://projects.tuni.fi/uploads/2023/02/cda7b3cc-euvip_2021_flipreid.pdf) motivates testing flip averaging. [Prior small tests](calibration.md) used another model. Here retain all previous catalog panels, opposing enrollment, both single quarter turns, original crop and the [shape baseline](texture.md). Mirror the masked 224 input horizontally, never select a preferred flip. Original shape and quantile fields remain fixed. Compare original vs unit-normalized mean of both unit embeddings in DINO alone, SigLIP alone or both. Apply each to setup, enrollment and probe, refitting the matching role means, four-direction half-strength nuisance transforms and enrollment reliability. Separately keep the original records and references, append two absolute differences between compensated neural comparisons from original and flipped probe under the original model. No side direction metadata in scoring.

Refit logistic head and thresholds in the unchanged nested folds per arm. Require baseline parity, fixed appearance fields and 64 bytes per object. Report direction-specific results, changed decisions and additional encoder passes. Shifted galleries are correlated. Averaging may hide asymmetry. No verified mirrored-pair labels in these panels. Reserve data remain excluded.

[Run mirror_extract.py](mirror_extract.py) and [mirror_score.py](mirror_score.py) from CameraLab after the shape study. [Counts](mirror-summary.csv), [shifts](mirror-shifts.csv), [direction and paired changes](mirror-directions.csv). Full control summaries reproduced. The extra two-network extraction took 45.72 seconds including loading 4668 photos after model initialization on a local RTX 2080 Ti. No crop fallbacks. Each averaged encoder needs two passes, and the change arm doubles both probe passes without altering enrollment.

| Variant | Original correct /440 | Original unfamiliar /827 | +90 correct /23034 | -90 correct /23034 | Unfamiliar /89509 | Wrong pairs /2936626 |
|---|---:|---:|---:|---:|---:|---:|
| Original |352|9|17882|17341|725|7649|
| DINO average |349|8|17806|17185|717|7880|
| SigLIP average |351|9|17933|17114|720|7935|
| Both averages |350|9|17782|17109|686|8077|
| Change |344|9|17441|16615|783|7890|

Averaging both removed 66 unfamiliar accepts and added 27, but lost 332 correct hits. No alternative improved pooled recognition. The original unfamiliar split compared different subsets for +90 (402/44854) and -90 (323/44655), so those errors alone do not identify a direction effect.

## Matched absent directions

Two agents reviewed this retrospective audit. Motivated by [nonmate search error measurement](https://nvlpubs.nist.gov/nistpubs/ir/2014/nist.ir.8034.pdf). Freeze the original unmirrored shape model, head fits, shifts and known probes. First replay published gates. Compare both single queries for each unfamiliar ID in each gallery, never fuse them. Report original and opposite parity assignments, each direction, combined per-probe, either and both per ID-gallery, and unique objects affected. Include known nonmate pairs once in combined evaluation. Refit thresholds only on other-category inner scores with both absent sides, once retaining equal mass per original ID by doubling known pair counts for raw calibration and once simply adding the absent rows. Both variants use all absent sides equally for confidence and recompute strict calibration allowances. No threshold choices by category outcomes. All evidence remains correlated.

[Run pairedside.py](pairedside.py) from CameraLab after the shape study. [Summary](pairedside-summary.csv), [shift counts](pairedside-shifts.csv). The initial implementation passed 88 known rows to a 44-row calibration helper and stopped before evaluation. The balanced arm now submits two 44-row calibration blocks, one per unfamiliar direction, preserving weights. All 1047 original parity replays matched.

| Gates | First correct /440 | First unfamiliar /1654 | Correct /46068 | Unfamiliar probes /179018 | Wrong pairs /4905824 | Either /89509 | Both /89509 | Unique affected /1047 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original |352|20|35223|1498|12628|899|599|69|
| Balanced |349|18|34615|1346|12958|803|543|64|
| Expanded |349|18|34615|1346|12628|803|543|64|

Under the original rule the previously examined parity gave 725/89509 unfamiliar accepts and its complement gave 773/89509. Comparing each direction on identical objects and galleries gives 838/89509 at +90 and 660/89509 at -90. There were 5015 and 4905 wrong raw pairs respectively from 1969198 comparisons per direction, plus 2708/967428 wrong known pairs. On original galleries the corresponding unfamiliar counts were 10/827 in both directions.

The pooled single-probe unfamiliar rate was 0.837%. For 899/89509 (1.004%) unfamiliar object-gallery combinations at least one side passed, including 599 where both passed. This secondary risk measure is different from per-query false acceptance. Across shifts 69 IDs triggered a false accept at least once and 50 did so from each direction, possibly in different galleries. All shifts overlap. Recalibration lost 608 correct hits and did not pass the original-gallery unfamiliar limit. No evaluation decisions used multiple probes.
