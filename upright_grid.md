# Same-type adaptation on nonplanar products

[Oriented pooling](https://cmmlab.xmu.edu.cn/pubs/bmvc2013.pdf) motivates checking whether suppressing orientation erases identity. Both agents reviewed. Use the same [rug layout](rug_planar.md) and fit fresh classifiers on four development categories. Compare an upright neural pass on identical bounding-box crops to the four-orientation average on those boxes, then to four orientations with quad correction. Keep aligned 4x4 color grids, byte layout, pretrained mining with top four same-type negatives and query features otherwise identical. Rotation augmentation is internal. Only the nominal catalog spin supplies test angles.

For each evaluation half of [category drop](category_drop.md), take the first 26 products per category from the opposite hash-ordered half for calibration, train on all remaining opposite-half products. Verify family isolation. Fit neural centers and logistic training with equal category weight, equal ID and query mass per type, retaining total number of fitting queries as weight. Report top-four fraction of available rivals. Pool calibration across types for one pair and confidence cutoff per arm and fold. Maximize correct under the 0.3% calibration pair cap and zero unfamiliar accepts. Four unfamiliar IDs per calibration gallery make the gates sensitive to individual products.

Keep every view and fallback. Report first and rolling galleries with known and absent counts, rankings, both error rates, affected unfamiliar IDs and outcomes by category. Check raw scores independently on each probe with 64 stored bytes. Same targets. Expect improved acceptance with training from the same product types and possible losses when upright information is removed. Reused development only. No rug blind data or T-LESS.

## Development results

Run upright_extract.py then upright_grid.py from CameraLab after rug_domain_extract.py. See [timing](upright-extract.csv), [fallbacks](rug-plane-extract-chair.csv) and [counts and thresholds](upright-grid.csv). All 387 families were distinct. Fit panels ranged from 7 to 35 products, so four mined rivals represented 11.8% to 66.7% of available nonmates. Verified 384 rows and reconciled directions and pair totals.

Method | Rolling correct /68112 | Top 1 | Unfamiliar /91672 | False pairs /3447136 | First correct /1408 | First unfamiliar /1688 | First false pairs /66704
---|---:|---:|---:|---:|---:|---:|---:
Upright | 15636 | 62280 | 148 | 682 | 321 | 1 | 20
Box | 17615 | 63271 | 336 | 924 | 364 | 1 | 17
Quad | 18069 | 60755 | 6 | 66 | 376 | 0 | 2

Rolling unfamiliar accepts came from 8, 10 and 2 products respectively. Orientation averaging improved ranking relative to upright. Quad gave the most correct accepts yet rejected 42686 correct leaders. It recognized only 432 of 21296 pillow searches. All three variants missed recognition badly under the zero-unfamiliar calibration rule. Retain the earlier approach. These counts repeat queries across galleries and are development results only.
