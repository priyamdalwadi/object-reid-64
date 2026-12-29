# Does fitting the reference bank change acceptance?

Two reviewers approved this ALOI development diagnostic. [Impostor cohort normalization](https://www.sciencedirect.com/science/article/abs/pii/S0167865597000688) and [out-of-fold prediction](https://scikit-learn.org/stable/modules/calibration.html) motivate checking for [training distribution shift](nested_levels.md) in the query reference bank.

Freeze majority bounds, native PP16 and GP16 and nested PP16 relative. Reproduce ID30, setup maximum times 0.25 and original query correction (mean best four of 128 fitting enrollments times 0.25). Compare the same 128 references in four blocks of 32, each encoded with the existing training fold that excluded that block from its map and level fit. Project each side query separately with the matching maps, bases and tables. Use the same final scoring head and scaler throughout. The head saw the fitting pairs. Pool all valid raw logits before taking the four largest. Use zero correction with fewer than four scores. Also test the midpoint of the two scalar corrections. Recalibrate first-gallery 24 and half-gap thresholds per arm. No reserve use.

Keep a single 64-byte record per evaluated enrollment. One support bank needs 8192 shared bytes of packed records. Midpoint needs 16384 unless recomputed. Report extra transforms, batch timing, bank score tails and top-four shares. Check control parity, unchanged rankings, gaps and ties, paired changes, both directions and error rates in first and rolling galleries. Smaller maps may shift reference scores or let a single block dominate. Repeated shifts remain dependent.

## Development results

Run [bank_shift.py](bank_shift.py) from CameraLab after nested levels. [Counts](bank-shift.csv) and [block diagnostics](bank-shift-cost.csv). All three controls reproduced. Rank order and ties were unchanged and gap differences were within 1e-12. No usable probe lacked four scores. The same final model scores the pairs in every variant.

| Record | Bank | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---|---:|---:|---:|---:|---:|
| PP16 | Final |113|6|15636|884|9284|
| PP16 | Midpoint |113|6|15628|887|9504|
| PP16 | Cross |113|6|15617|873|9988|
| GP16 | Final |113|13|15815|1067|10494|
| GP16 | Midpoint |113|14|15830|1107|10340|
| GP16 | Cross |113|14|15815|1144|10186|
| Nested PP16 relative | Final |114|7|15649|961|9702|
| Nested PP16 relative | Midpoint |114|8|15675|982|9460|
| Nested PP16 relative | Cross |114|8|15691|965|9812|

Cross-fitting shifted the mean of the strongest four scores from -1.470 to -1.395 for nested PP16. The average block 99th percentile moved from -1.141 to -1.035. Across all cross-fit blocks the share of top-four slots ranged from 16.9% to 34.7%. The nested version gained 63 and lost 21 hits against its control, with 19 new and 15 removed unfamiliar accepts. It missed 15708 by 17, exceeded the first unfamiliar limit by one, and recorded 372, 134 and 459 unfamiliar accepts per 33040 by panel. All arms had 15 wrong known accepts.

Packed support records require 8192 bytes or 16384 at midpoint. Extra shared dense transforms and bases for cross and midpoint require 19660800 bytes for GP16, 20447232 for PP16 and 20447360 for nested PP16 including levels. These figures exclude the unchanged shared model, setup and transient arrays. The PC implementation forms serialized reference records during scoring and retains intermediate features for diagnostics. Mean times per 280-probe batch across calibration and evaluation were 37-41 ms for the original correction and 58-63 ms for cross, about 96-104 ms for both combined. These exclude feature extraction, common preprojection and main gallery scoring. Gains were method dependent and do not establish a new default. No independent or edge run.
