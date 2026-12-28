# How unusual is a winning match?

Two reviewers cleared all combinations before evaluation. Related [score normalization](https://www.isca-archive.org/interspeech_2017/colibro17_interspeech.pdf) and [earlier catalog work](cohort.md). Keep both 64-axis [physical maps](invariant.md) trained with four or twelve views. The old raw floor leaves at most 14795 or 14840 correct leaders of 18480 respectively, below 15708 required. No change to 64-byte enrollment or ranking.

For each frozen head independently use the original calibration gallery. Compare the old raw cutoff with one allowing at most 55 of 6116 wrong pairs (strictly under 0.9 percent). Both directions count. Include invalid trials as rejections and never split ties. For each query form top plus half gap and compare it with subtracting half or all of the mean or median of valid nonwinners, including the runner-up. Also subtract the mean and divide this difference by population SD of those competitors floored at one. Require a unique winner with a valid runner-up. Use no information from other probes. Calibrate each confidence cutoff on all 236 absent calibration probes, allowing at most two, independent of either raw floor.

Report first and all overlapping shifts, each panel and direction, paired gains and losses relative to the original decisions, pair errors and raw-only ceilings. Require control parity. Centering may rescue difficult probes but can exaggerate an isolated accidental match. The larger pair allowance may fail to transfer. No reserve or new test data.

## Results

Run [turn_context.py](turn_context.py) after the invariant study. [All counts, thresholds and paired changes](turn-context.csv). The original decisions reproduced. Verified the paired accounting in all 192 summary rows, identical pair counts across confidence adjustments and identical confidence thresholds across raw floors.

| Training views | Raw floor | Raw-only correct ceiling /18480 | Wrong pairs /2568720 | Original correct /18480 | Original unfamiliar /99120 | Half mean correct | Half mean unfamiliar |
|---|---|---:|---:|---:|---:|---:|---:|
| Four | Original |14795|3806|13404|824|13258|718|
| Four | Relaxed |16933|28996|13479|913|13503|995|
| Twelve | Original |14840|4774|13463|855|13335|821|
| Twelve | Relaxed |17085|32780|13574|910|13607|1060|

The relaxed floors produced 1.13% and 1.28% wrong pairs respectively on overlapping development galleries despite meeting the 0.9% calibration budget. With original confidence, the twelve-view model recovered just 111 of the 2245 additional eligible correct leaders. With relaxed floor and half mean, 364 previous misses were rescued but 220 earlier hits were lost. This highest hit count failed both error limits. No confidence adjustment increased correct acceptance at either original floor. Half mean at the original floor eliminated the 19 wrong known decisions in each model, but lost 146 and 128 net hits respectively. All results use single probes and the unchanged 64-byte record. No independent test.
