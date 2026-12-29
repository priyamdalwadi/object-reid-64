# Planar alignment for a same-category study

Both reviewers approved development only after [eligibility](rug_eligibility.md). The [Oxford instance recognition practical](https://www.robots.ox.ac.uk/~vgg/practicals/instance-recognition/) describes projective changes of planar surfaces. Test a specific hypothesis for products lying flat. Inspecting the first fitting image motivated this geometry. No general 3D claim. Leave prior benchmarks unchanged.

Compare frozen mix0.25 fold 0 and its original gates to a same-type model with bounding-box resize or a convex contour quadrilateral mapped to a square (primary). Reject small, degenerate or poor hull fits and fall back to the box. Count fallbacks. Use 224-square neural inputs, average embeddings over four in-plane orientations, normalize. These transforms provide no new trials. Center on fit images and use 128 seeded Gaussian signs per neural branch for pooled opposing views. Store 16 L bytes and 16 packed chroma bytes (4 bits per channel) for a 4 by 4 Lab grid. Align opposing grids and queries by minimum mean absolute color error using one right-angle rotation across all channels. Resolve enrollment order by lexicographic grid bytes. No angle, file or identity metadata in scoring.

Train standardized logistic C=1 on 48 fitting products only, unit mass per query, half positive and half negative with equal negative mass on all and top four by fixed pretrained cosine (no fitted mining model). Inputs are two sign cosines, channel log errors, inner and outer lightness error, lightness correlation and rotation gap. Use raw plus half winner gap. Calibrate on 40 separate products to maximize accepted correct with 0.3% pair allowance and zero unfamiliar accepts over all shifts. Also report the original baseline recalibrated the same way. Keep wrong accepted IDs separate. Report first and rotating 22-record galleries, two opposite views, one nominal +/-90 probe, starts 0/45/90/135. Same 64 bytes, >=85% correct, both false rates <1%. Calibration is descriptive. Require primary to clear first and rolling calibration targets before considering an independent run with new reviews. No blind access here.

## Development outcome

Run rug_features.py, rug_planar.py and rug_baseline.py from CameraLab. [Extraction](rug-plane-extract-fit.csv) used 35.16 seconds for 384 fitting photos and 28.99 for 320 calibration photos on the desktop, including both methods with four orientations each and excluding model loading. Four and ten images respectively fell back to boxes. No full-frame fallback. [Original transfer](rug-baseline.csv) reproduced fold 0 development and [same-type training](rug-planar.csv) used fixed pretrained similarity mining independent of fitted weights. Field scope_offenders is repeated, count once per method, role and scope.

Calibration | First correct /176 | Rolling correct /7040 | Rolling unfamiliar /5760 | False pairs /274560
---|---:|---:|---:|---:
Frozen | 128 | 4989 | 12 | 154
Recalibrated | 142 | 5654 | 0 | 0
Box | 163 | 6358 | 0 | 0
Quad | 170 | 6864 | 0 | 0

These results include threshold selection. Both trained models accepted many unfamiliar fitting searches under the calibration thresholds (box 387/9984, quad 706/9984). The latter affected nine fitting products. This raises a serious risk of poor transfer. Only the paired comparison between box and quad isolates the effect of rectification.
