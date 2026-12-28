# Frozen same-category transfer

Three reviewers approved this follow-up after the [chair experiment](quarter.md) missed its unfamiliar acceptance target. The chair outcome remains a separate failure. The test asks whether the same descriptor transfers to other objects, without searching across new panels for a passing one.

## Freeze before scoring

Use Amazon Berkeley Objects [credit and license](abo.md). Fixed categories TABLE, SOFA and LAMP. Group spins globally by item, model number, model name and linked photo IDs. Exclude any family spanning more than one category, all earlier spins and overlapping imagery. Require nonempty model number. Visit representatives in SHA256 order within categories in the listed order. Check complete 0, 90 and 270 views and exclude exact and near duplicates via the 256-bit distance-four dHash screen against prior objects and earlier selected families. Keep the first 122 eligible per class. Do not substitute categories if one falls short. If short, report the available count and treat the primary 300-unknown target as unverified.

One 22-ID gallery per class, one 0-degree enrollment, both 90 and 270 for known probes. Select one alternating sign per absent identity (100 per class). No other query image is scored. Pooled empirical targets at least 113/132 accepted, at most 2/300 unfamiliar accepts and 93/9372 false pairs. Report each class, adverse outcomes and both directions. Each group of 100 unknowns would need zero errors to meet the target separately. No re-sampling. No claim of 95% confidence based on three galleries.

Primary is the original [locked](quarter-lock.csv) log-base model and gate. Also report neural512 as control. One predeclared secondary stricter gate keeps log-base and the original gap. Using the four old calibration galleries only, compare each calibration chair at both angles against all three galleries where it is absent. Take the greater of the existing cutoff and one floating point step above the largest impostor winner across those trials (including ties). There are only 88 calibration identities, not 528 independent probes. Lock the exact number before scoring. No tuning on new objects or earlier chair validation. No claim of priority.

[Gate lock](transfer-lock.csv). On the original 88 calibration IDs the conservative rule yields 5.563828122820426 and reduces true hits from 172 to 162 of 176. The model, original gate and neural-only control are unchanged. No new test image features or scores were used in setting this rule.

## Results

The transfer failed. [All counts](transfer-results.csv). [Sample](transfer-sample.csv) and [integrity hashes](transfer-hashes.json). One sofa and five lamp candidate families were excluded by the duplicate filter. No segmentation fallback on the 498 inputs. Same-class galleries and full sweep of all 22 records.

| Original chair gate | Correct accepted | Unfamiliar accepted | Wrong pairs |
|---|---:|---:|---:|
| Tables | 44/44 | 9/100 | 9/3124 |
| Sofas | 39/44 | 8/100 | 9/3124 |
| Lamps | 44/44 | 14/100 | 39/3124 |
| Pooled | 127/132 | 31/300 | 57/9372 |

The original gate ranked all known objects first, accepted 96.21% of known probes and passed 0.61% of nonmate pairs. It accepted 10.33% of absent probes. Even the conservative alternative accepted 17/300 (5.67%) at 124/132 correct, while the neural control had 9/300 at 95/132 correct. Each probe has 22 opportunities for a false match. Pairwise error alone does not establish open-set reliability. All scores were checked against independent counting logic. These outcomes remain public if the panels are subsequently used for development.

Run transfer_gate.py from CameraLab using the earlier calibration artifacts. The selection code is transfer_pool.py. To reproduce from the frozen manifest, place transfer-sample.csv in abo and fetch images to its listed paths. Then run transfer_final.py prepare followed by transfer_final.py score.
