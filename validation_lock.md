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
