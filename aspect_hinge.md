# Directional view matching

[Chu et al.](https://arxiv.org/abs/1910.04104) learned separate metrics for different viewpoint relationships. Following the [development audit](view_cues.md), test whether directional width change is useful without pose labels. Both agents reviewed before scoring. Prediction is higher rank on thin enrollment, with risk of increased unfamiliar acceptance.

Use the eight frozen category exclusions. Fit balanced pair logistic regression (C=1, total weight 240 on full calibration, half per class per identity). Control uses raw, DINO, SigLIP, negative color and edge errors (zero fill unavailable with missing flag), and both positive and negative parts of probe minus candidate log2 aspect. Treatment adds the first five scores times each hinge. Fit standardization inside each fold. Cross-fit leaving out each calibration type, then refit on calibration only. Recompute all scores, winners and gaps. Allow 0.1% cross-fit raw nonmates and require gap strictly above third largest eligible absent spin peak. Check refit drift.

Report first and rolling measured quarter turns with two opposite enrollment views, 22 records of 64 bytes each. Split paired errors by thinness for diagnosis only. Compare to archived excluded results as context. Both false rates must be below 1% with at least 85% correct acceptance. Reused development only.
