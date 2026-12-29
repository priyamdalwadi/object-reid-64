# Does each cue independently support the winning ID?

Two agents reviewed before this development run. Inspired by [open-set uncertainty](https://arxiv.org/abs/2408.14229) and our [previous rival comparison](relative_winner.md). Earlier bounds imply this cannot pass the full test with the existing raw floor. Measure the exact loss from that floor separately, then isolate what better rejection can recover. We expect better confidence on lookalikes if different cues disagree. A strict maximum on start-zero calibration may generalize poorly.

Freeze [pose fold](pose_fold.md) smooth one-start ranking, 64-byte gallery records, raw threshold and evaluation. Cross-fit inside the 240 training products, omitting chairs together, tables, sofas or lamps. Refit means, scaler and smooth pair head on retained categories at zero start. Use all four starts for omitted training predictions. Each product gets equal total weight one across both directions and all shifts. Fit standardized L2 logistic regression C=1 on unique correct winner vs everything else. Compare original top plus half gap, learned top and gap, then learned top and gap with 18 additional columns. Split signed logit contributions into DINO, SigLIP, lightness, chroma, edge and coverage. Use winner contributions, margins over the overall runner and margins over the strongest other candidate in each cue. Exclude intercept. Retain constant terms with unit scale.

Reject ties. Calibrate each confidence strictly above every unique absent winner before raw filtering on start-zero calibration. No fallback. Require original count reproduction, identical pair errors and rank, and report first and rolling results by category and start, raw ceiling, gains and losses. The 252 original and 387 extra products are reused development data. No independent test. Targets remain 85% accepted at measured +/-90 degrees and under 1% each for false pairs and unfamiliar accepts.

## Findings

Only 54343 of 68112 extra-category searches (79.78%) had the right unique winner above the raw threshold. Ranking missed 3082. The raw floor excluded another 10687, of which 8374 were pillows (see [per-panel counts](cue-vote.csv) for rank minus eligible by start). Even perfect confidence would fall 3553 hits short. First galleries also fell short at 577/704.

| Confidence | Original correct /11088 | Extra correct /68112 | Extra unfamiliar /251432 | Extra wrong known |
|---|---:|---:|---:|---:|
| Fixed |9218|41023|2102|7|
| Learned top and gap |9621|42864|2930|0|
| Learned cue agreement |398|4375|649|0|

[Run cue_vote.py](cue_vote.py) from CameraLab after pose_fold. Every fixed count reproduced. Extra false pairs stayed 40106/6961856. Learned top and gap gained 2059 hits and lost 218 but violated the unfamiliar budget both rolling and first (36/2392). Cue agreement collapsed at every start. The two coverage margins were constant in training. The model used 42170 positive labels across 76800 correlated training searches. We have not identified which inputs drove the high maximum calibration threshold. Neither learned rule qualifies for transfer.

Focus on improving the pair evidence for pillows, while preserving rejection on stools and planters. All 387 extra products remain development data.
