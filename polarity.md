# A compact estimate of opposing color distributions

Motivated by [integrating model views](https://mlanthology.org/cvpr/2004/ferrari2004cvpr-integrating/) and [earlier uncertainty studies](uncertainty.md). Reproduce [outline and empty](rim.md) on all ALOI development panels. Two reviewers requested exact swap symmetry and clipping checks. Keep setup24-log, 2026, both support paths, ID30 fit, pair allowance 24 and independent half-gap gates.

Replace bytes 60 to 63 with 24 signs of front minus back continuous histogram and a byte for total variation (TV), half the L1 distance times 255 rounded to nearest even. Ties inherit the first nonzero sign, all equal uses zero bits. Decode p from squared normalized palette digits. Divide it by sign into two disjoint unit distributions u,v. Set d to the smallest of decoded TV/2 and the two subset masses. Use p plus or minus d(u-v), reverting to p for empty subsets. Check mean, nonnegativity, unit mass and swap symmetry.

Compare the larger or smaller of two log-transformed BC similarities as replacements for the original mean-histogram similarity. Also test retaining mean plus decoded TV, and retaining mean plus both extrema and TV. Zero the original shape comparison in all four cases. Refit all shared parameters. Report raw count parity, coverage, TV clipping and collapse, repeated errors and both scopes. These estimates cannot reproduce exact views. A maximum may reward impostors while a minimum may suppress genuine matches. Extra features change scorer capacity. No independent data.

## Results

[Runner](polarity.py), [codec](palette_views.py), [paired counts](polarity.csv), [coverage](polarity-coverage.csv). Run from CameraLab after the rim study. Both controls reproduced. Of 417 valid enrollments, 5 required clipping and none collapsed to identical endpoints. The mean palette had 5479 zero digits of 10008. Endpoints had unit mass, reconstructed the decoded mean and exchanged under view reversal within tolerance. The score rules are symmetric. Byte round trips passed. The outline control has 12 inputs. Empty and both single-endpoint rules have 11 active inputs plus a zero column. Mean with TV adds one, and all adds three.

| Rule | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | Wrong pairs /2568720 | Recurring errors |
|---|---:|---:|---:|---:|---:|---:|
| Outline |109|7|15227|907|11858|687|
| Empty |110|7|15202|883|11594|677|
| Higher similarity |109|7|15307|939|11506|667|
| Lower similarity |107|7|14707|800|10780|598|
| Mean and TV |109|6|15131|857|10934|642|
| All |109|6|15069|919|11044|656|

Higher similarity gained 237 and lost 157 hits versus outline. Unfamiliar accepts increased by 32, even though errors among the 28 recurring pairs decreased by 20. Net hit changes were -78, +172 and -14 across panels. Panel two still had 636/33040 unfamiliar accepts. No wrong known accepts or valid top ties. The higher rule fell short by 401 rolling hits and four first hits. The improvement is concentrated in one group and repeated trials overlap. No independent evaluation.
