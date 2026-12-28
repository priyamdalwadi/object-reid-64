# Calibration on Amazon Berkeley Objects

Both reviewers approved this exploratory comparison for both datasets before scoring. Reuse the [frozen data, preprocessing and probe schedules](abo.md). Focus on original 64-byte records, the strongest chair ranker. No extra per-object information.

Five fixed folds hold out whole query IDs. Group likely variants by sneaker brand and the Rivet Fun chairs. Fit separately by dataset and view schedule on training IDs and training galleries only. Evaluate held-out queries against the full gallery (22 or 60, including shared distractors). Remove the true ID and recompute for unknowns. Training galleries are smaller. These previously inspected data cannot serve as fresh validation.

All rules require a unique winner. Use the lowest raw threshold yielding strictly below 1% singleton false matches in training. Compare four policies.

1. Raw only raises this floor enough for below 1% unknown accepts.
2. Gap adds a minimum top minus runner-up at the initial floor.
3. Cohort adds a minimum top minus mean of others at the initial floor.
4. Joint searches the initial floor and each higher training unknown maximum plus one floating point step, adding a gap.

At each floor use the least nonnegative extra cutoff yielding below 1% training unknown accepts. Maximize training correct accepts, breaking ties by lower training unknown count then lower floor. Test without adjustment. Report singleton wrong pairs above the raw gate independently of gallery filters. Also compute a diagnostic recognition ceiling at a single global raw cutoff satisfying the pooled pair constraint, using test labels for this bound only. Failures are expected from overlapping scores, extreme-value calibration and gallery size shifts.

## Original results

[All counts](calibration-results.csv) and [fold cutoffs](calibration-folds.csv). Run calibration.py ROOT from CameraLab with the ABO assets. Joint gave 28/44 correct, 3/44 unknown accepts and 3/924 false pairs on quarter turns. Raw alone gave 24/44, 1/44 and 1/924. Even the hindsight global cutoff bound was 31/44 under the pair constraint alone. On sneaker single-view enrollment joint gave 55/240 correct, 3/240 unknown accepts and 48/14160 false pairs. No schedule reached all targets.

## Second review and frozen plan

Both agents approved a follow-up on both datasets. Replace all record fields with two 256-bit sign blocks. Use original inputs and separately average original and horizontal mirror embeddings, never select the better flip. Per backbone average unit features over flips then enrollment views. Subtract the mean enrollment vector of training IDs only, equally weighted. Apply fixed QR random projections with seed 2026 independently per block, unit-normalize projected queries (norm floor 1e-12), encode zero as positive. Score via mean cosine against two unpacked sign blocks. No extra record fields. Refit the same four gates per fold and arm. Small training galleries could bias centering and mirroring could lose asymmetric detail. Development evidence only.

## Centered results

[All counts](centered-results.csv) and [fold cutoffs](centered-folds.csv). Joint on quarter turns yielded 20/44 correct with four unknown accepts without mirroring, 17/44 with three when mirrored. On sneakers with one enrollment image, joint without mirroring achieved 75/240 with 1/240 unknown accepts and 134/14160 false pairs. No target met. Shared float32 projections cost 1,179,648 bytes and the shared mean costs 4,608 bytes per deployed transform in addition to the networks. Mirroring doubles feature extraction. The offline image feature cache is excluded from scoring after packing.

## Third review and frozen plan

Both agents reviewed both datasets. Reuse original records. Compare the fixed score with logistic scoring on separate DINO and SigLIP sign similarities, then with three more terms from board44 (chroma similarity, signed bounds penalty and signed shared reference correction). Standardize training pairs only, balanced L2 logistic C=1, seed 2026, no interactions. Fit the four gates on the same training pairs as the model, which may be optimistic. Evaluate strictly on the existing held-out query folds.

Also bound what further tuning could do. Use held-out labels only in a separate diagnostic. Permit a different raw threshold plus either a gap or cohort threshold per fold. Optimize the number of correct accepts with dynamic programming across folds using pooled strict error budgets for both singleton nonmatches and unknown probes. Count ties as groups, reject tied winners, allow rejection of everything. Report unrejected rank hits separately. The bound is specific to these score matrices and gate families.

## Component scoring results

[Counts and bounds](pairwise-results.csv) and [thresholds](pairwise-folds.csv). Run pairwise.py ROOT with scikit-learn 1.8.0. The five-term model ranked all 44 chair views correctly but with joint gating only 28 were accepted, with 3/44 unknown accepts and 16/924 false pairs. Even retrospective optimization under both budgets gave 36/44 versus the 38 needed. The corresponding original and two-term limits were 32 and 30. These bounds cover raw plus either margin, with even the choice of margin allowed to vary by fold. Tightening raw to the weakest retained genuine hit cannot lose hits or increase errors. For every such threshold and unknown budget the weakest safe margin retains the most hits. The dynamic program combines those options under both budgets. For sneakers even the best unfiltered rank count among these models was 144/240.

## Fourth review and frozen plan

Two reviewers approved a seven-term extension on both datasets. Add one symmetric normalized score per backbone to the five features. For each block average two z scores equally. Use continuous unit L1 queries versus reference signs and enrolled signs versus continuous unit L1 reference queries. Pool all 1368 rows in the shared COIL and ALOI banks. Use population standard deviations floored at 1e-6. Compute from the packed codes without retaining per-object statistics. Same folds, logistic training, gates and bounds. Correlated references and domain shift could limit gains.

## External reference normalization results

[Counts](normalized-results.csv) and [thresholds](normalized-folds.csv). Run abo_reference_calibration.py ROOT. The shared bank arrays occupy 4,202,496 bytes, already used in the baseline. Added median single-thread CPU feature time on this PC was about 1.27 ms for 22 records and 1.63 to 1.66 ms for 60 records. This excludes the encoders and is not an edge-device timing.

| Primary chair test | Correct accepted | Unknown accepted | False pairs | Hindsight limit under both budgets |
|---|---:|---:|---:|---:|
| Original raw | 24/44 | 1/44 | 1/924 | 32/44 across gates |
| Original joint | 28/44 | 3/44 | 3/924 | 32/44 across gates |
| Five-term joint | 28/44 | 3/44 | 16/924 | 36/44 across gates |
| Seven-term joint | 29/44 | 1/44 | 14/924 | 37/44 across gates |

For the quarter turns the targets require 38 correct, zero unknown accepts and at most nine wrong pairs. Even the most favorable retrospective limit above falls short. The bound covers only the stated scores and cutoffs. It is not a limit on other 64-byte systems. No tested setting passed. Sneaker angles are unknown. On the one-photo sneaker schedule the original raw gate gave 51/240 correct, 2/240 unknown accepts and 2/14160 false pairs. More rejection alone cannot fix low ranking accuracy.

All 112 summary rows were reconciled with 560 fold rows, including the repeated original baseline. Further tuning on these products risks selection bias. A future evaluation needs independently collected, labeled identities, especially for rare unknown errors. Even zero in 44 independent trials would have a one-sided 95 percent upper limit of about 6.6 percent, and these 44 views share 22 identities.
