# Frozen transfer to new product families

Two reviewers approved this independent identity check. Freeze [within-panel training](lookalikes.md) with [one calibration identity](identity_gate.md), chosen for the lowest rolling unfamiliar count among settings passing both pooled development checks. Hold fixed weights from lookalikes-fit.csv, reconstructed training transforms, raw floor -0.030197592284153526 and top plus half-gap 7.245785385190307. Two opposing views at 0 and 180 per 64-byte enrollment. Score each labeled 90 and 270 view separately. [ABO](https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html) provides 72 frames at five-degree azimuth increments. Credit and license in [abo.md](abo.md). This is a catalog spin test, without independently measured camera precision or physical uniqueness.

Use TABLE (trained category), OTTOMAN, SHELF and DESK in this order. Exclude every component linked to prior local spin files or spin manifests using the [global catalog audit](look_data.py). Require single-category components, keep only first eligible spin per component in ascending SHA256 order of exact spin ID, require nonempty model number excluding none, null, n/a, unknown, generic, na, 0 and -. Acquire 00, 18, 36 and 54. Skip missing or unreadable sets, exact SHA duplicates across IDs and [256-bit dHash](quarter_split.py) distance at most four versus any earlier local ABO image or already selected identity. No comparisons within one spin for this screen. This could remove genuine lookalikes and bias results upward. Keep first 42 eligible per class. No class replacements. Shortfalls leave the planned check incomplete. No score access before manifest freeze.

First 22 per class enrolled, 20 unfamiliar. Rotate across all 42 starting points. Keep failures, require unique winners and both frozen gates. First pooled need 150/176 correct, at most 1/160 unfamiliar and 72/7216 wrong pairs. Rolling need 6284/7392, at most 67/6720 and 3030/303072. Report per category, unique offenders, and counts with shared identities. Just 80 distinct first unfamiliar objects. No population claim or validation retuning.

## Sample freeze

[Selection script](family_pool.py) and [manifest](family-manifest.csv). Compared with 7260 prior local images. Eligible unused components with representative candidates numbered 88 tables, 72 ottomans, 63 shelves and 57 desks. In the inspected hash-order prefix before reaching 42 per class, one ottoman and one shelf were excluded for near-image matches. No missing or exact-duplicate exclusions. All 672 selected images have distinct hashes. Run [family_transfer.py](family_transfer.py) from CameraLab after the development prerequisites with each manifest file under abo. The committed manifest fixes membership independent of later local downloads.

## Independent results

[Complete category and direction counts](family-transfer.csv). Before scoring, all 12 development summaries matched with the stored weights and reconstructed training transforms. There were no crop fallbacks, invalid probes or wrong known accepts. Independent counting from unsorted identity rows reproduced correct accepts, wrong known accepts, unfamiliar accepts and nonmate passes in all eight category checks.

| First gallery | Correct /44 | Rank one /44 | Unfamiliar /40 | False pairs /1804 |
|---|---:|---:|---:|---:|
| Tables |39|44|0|2|
| Ottomans |44|44|1|17|
| Shelves |17|43|0|16|
| Desks |16|42|0|53|

| All 42 shifts | Correct /1848 | Rank one /1848 | Unfamiliar /1680 | False pairs /75768 |
|---|---:|---:|---:|---:|
| Tables |1604|1848|0|88|
| Ottomans |1797|1848|6|924|
| Shelves |844|1826|0|814|
| Desks |1021|1799|0|2046|

Primary pooled 116/176 (65.91%) correct, 1/160 (0.625%) unfamiliar and 88/7216 (1.22%) false pairs. Rolling 5266/7392 (71.24%), 6/6720 (0.089%) and 3872/303072 (1.28%). Both pooled checks missed recognition and pair targets. Wrong pairs measure raw verification before the gallery confidence veto. The six rolling unfamiliar accepts were two ordered confusions involving two probe identities.

Tables, the previously trained category, met all point targets on the new families in both checks. This small subgroup cannot establish a population error rate. For shelves and desks together, 85 of 88 first known probes ranked correctly. Eight correct leaders failed the raw check and 44 failed confidence, leaving 33 accepted. There is a transfer problem for both ranking confidence and absolute verification scores. Lowering all thresholds would not address excess pair errors. A future test should investigate score normalization using independent same-category references. Do not retune on these 168 objects.
