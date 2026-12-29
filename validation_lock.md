# Locked given-panel validation plan

Two reviewers recommended a single development-only reproducibility and separation audit before validation. Freeze [a5c668b](https://github.com/priyamdalwadi/object-reid-64/tree/a5c668b) score_mix asinh with w=0.25. Use corresponding development fold i fitted maps, palettes, reference banks, native a=1 and maximum a=2 heads and 0.75/0.25 corrected scores. Use exact panel thresholds in score-mix.csv. No retraining on validation data, replacement method, or selection on outcomes. Reproduce development scores from fresh process and check input IDs, files and old split records before starting. Stop on mismatches.

[ALOI](https://dare.uva.nl/id/e67fac78-2f80-49fd-90f8-a945240141fa) physical views and supplied masks. Exclude 420 development IDs and both known duplicate IDs per turn_input.py. Sort remaining IDs by SHA256 of ASCII holdout-v1- followed by decimal ID. Take first 420, never open remaining 158. Sort selected by SHA256 of decimal ID. Recompute unit CLIP centers as normalized means over development fronts by turn-dev.csv with turn_extract preprocessing. Assign selected fronts to 140 slots per center by SciPy linear_sum_assignment on negative cosine, maintain decimal hash order within panels. This is transductive benchmark curation including unfamiliar fronts. Give each gallery its fixed panel model for ALL searches, never route by query. Enrollment 0 and 180, query 90 and 270 separately. Keep original missing handling, reject ties, never remove failures. No prior knowledge of true probe identity during scoring.

Primary pooled first galleries (22 enrolled per panel) need at least 113/132 correct, at most 7/708 unknown accepts and 183/18348 false pairs. Also require rolling sensitivity across 140 shifts at least 15708/18480, at most 991/99120 and 25687/2568720. Report panels separately even if pooled passes. Report two directions, wrong known, and first-gallery 95% percentile intervals from 10000 stratified identity bootstrap draws (seed 2026, fixed galleries, resample paired sides together within role and panel). Point targets do not imply population guarantees. No claims about real edge hardware, unsegmented inputs or other datasets.

## Separation audit before holdout

Fresh process [audit](validation_audit.py) reproduced all 60 rows including thresholds. Ordered IDs in physical, native-image and warp caches matched turn-dev.csv exactly. Fit and support banks are built in memory from these data and setup-only color palettes from the same IDs. Earlier project sampling in aloi.py, prepare27.py, validate32.py, screen41.py and fresh44.py follows the five selection rounds in turn_input.py. The last 120 matched v2/ids.json. No project validation IDs identified in those inputs. This cannot rule out foundation-model pretraining overlap.

SHA256 of selected IDs as little-endian int32 in pre-cluster order is 12c0949cd59c6d4c59afba98cde6908e52c4fae9b0c68e99a2598ba7da4586e0. Local cache SHA256 values follow.

    physical cdee07344c42bfbbebaaafea4bc58185b58ecb029a22edf5daa2f598a0ccf4f0
    native-image fe2872936029a70315a060d43d9ebbb092790203d53b3f829c1bb1ea2ed5e3a6
    warp 5f52c702e94293a95279d20de5d49711fe71dac8c76d2116cb490e0613409b84

## Locked result - missed recognition

Run validation_audit.py, validation_extract.py and validation_score.py in order from CameraLab. The first scorer invocation exited before reporting because the shared driver tried to export an empty development table. Restored that local CSV from the tracked copy, skipped that export in external mode and repeated unchanged scoring. No gate or model changes. [Panel and direction counts](validation-counts.csv) and [paired identity intervals](validation-intervals.csv).

| Pooled check | Correct accepted | Unfamiliar accepted | False pairs | Wrong known |
|---|---:|---:|---:|---:|
| First |107/132 (81.06%)|4/708 (0.56%)|68/18348 (0.37%)|0|
| Rolling |15156/18480 (82.01%)|947/99120 (0.96%)|10164/2568720 (0.40%)|0|

First-gallery 95% intervals are 72.73-88.64% recognition, 0-1.27% unfamiliar and 0.26-0.50% false pairs. The sample does not establish a population unfamiliar rate below 1%. First ranks were correct on 126 of 132, but 10 lost the raw check and 9 the confidence check. Six were misranked. 49 of 66 enrolled objects were accepted from both directions, 8 from neither. Panel 1 accounted for 15 of the 25 misses. Its rolling recognition was 3912/6160 (63.51%). Panels 0 and 2 exceeded 1% rolling unfamiliar accepts. Repeated galleries reuse the same objects.

No tuning or alternative candidate on this holdout. The remaining 158 are excluded from retries. A future independent claim needs fresh evidence. This tests 64 bytes of persistent enrollment per identity, separate from shared bank, encoders and temporary tensors, using two enrollment views and a curated panel. No Jetson claim.
