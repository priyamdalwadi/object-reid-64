# Complete quarter turn eligibility

Two agents reviewed this pose-only extension of the [T-LESS audit](tless_inventory.md). Retain mode 0 for full object coverage. Test all 18 distinct quartets per object and elevation. In each 72-frame block require all four directed adjacent rotations (including wraparound) within one degree of 90 and their signed axes within one degree of the block axis. Require both opposite pairs within one degree of 180. Require at most one degree of camera center elevation variation over the quartet in object coordinates. List every eligible within-block start, overlapping failure counts and coverage by elevation. No images, no recognition test. Do not remove difficult objects to qualify a setting.

## Results

Run tless_quartets.py from CameraLab. [Eligible starts](tless-quartets.csv) are offsets within the labeled block. Frame IDs are 72 times block plus start plus 0, 18, 36 or 54. No missing frames. All 30 IDs have valid quartets at every elevation. 4756 of 4860 quartets qualify. Overlapping failures include 50 quarter-angle, 37 half-angle, zero signed-axis and 55 elevation-span violations.

|Elevation (deg)|5|15|25|35|45|55|65|75|85|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Valid out of 540|535|536|534|535|537|529|519|520|511|
|Minimum per ID|16|17|16|15|17|9|4|3|2|

These are annotated physical rotations to tolerance, not exact angles. The 30 objects remain unscored. Same-elevation quartets do not establish cross-elevation recognition.
