# Directional view matching

[Chu et al.](https://arxiv.org/abs/1910.04104) learned separate metrics for different viewpoint relationships. Following the [development audit](view_cues.md), test whether directional width change is useful without pose labels. Both agents reviewed before scoring. Prediction is higher rank on thin enrollment, with risk of increased unfamiliar acceptance.

Use the eight frozen category exclusions. Fit balanced pair logistic regression (C=1, total weight 240 on full calibration, half per class per identity). Control uses raw, DINO, SigLIP, negative color and edge errors (zero fill unavailable with missing flag), and both positive and negative parts of probe minus candidate log2 aspect. Treatment adds the first five scores times each hinge. Fit standardization inside each fold. Cross-fit leaving out each calibration type, then refit on calibration only. Recompute all scores, winners and gaps. Allow 0.1% cross-fit raw nonmates and require gap strictly above third largest eligible absent spin peak. Check refit drift.

Report first and rolling measured quarter turns with two opposite enrollment views, 22 records of 64 bytes each. Split paired errors by thinness for diagnosis only. Compare to archived excluded results as context. Both false rates must be below 1% with at least 85% correct acceptance. Reused development only.

## Results

All first and rolling denominators, paired changes and stratum sums checked. Run aspect_hinge.py from CameraLab. In [results](aspect-hinge.csv), thin is twice the probe flag plus the true template flag, with -1 for totals. The flag for the true record is for reporting only. See [gate drift](aspect-hinge-audit.csv).

Rolling | Correct / 68112 | Unknown / 91672 | False pairs / 3447136 | Top 1
---|---:|---:|---:|---:
Original excluded | 56141 | 2987 | 7876 | 66254
Control 8 | 42029 | 2852 | 12386 | 66255
Directional 18 | 29853 | 2069 | 14740 | 66008

First galleries also failed (837 and 583 correct of 1408, 54 and 37 unfamiliar of 1688). Compared with control, the interactions raised thin-enrollment pillow hits from 62 to 171 and thin-probe hits from 228 to 773. Other pillow hits fell from 6703 to 3741. Overall 1184 gains cost 13360 losses. Distinct accepted absent calibration spins summed over fits rose from 16 to 43 after refitting in both arms. No promotion. A mask variable collision halted the initial attempt before any complete comparison. The archived run restarted from scratch.
