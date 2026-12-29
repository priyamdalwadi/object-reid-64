# Does the matcher rely on fixed camera position?

Two agents reviewed this development-only test. [ETH-80 by Leibe and Schiele](https://www.mpi-inf.mpg.de/de/departments/computer-vision-and-machine-learning/research/object-recognition-and-scene-understanding/analyzing-appearance-and-contour-based-methods-for-object-categorization) has centered crops with common scale per object in the [256-pixel archive](https://datasets.d2.mpi-inf.mpg.de/eth80/eth80-cropped256.tgz). A [manifest check](eth80_manifest.py) confirmed 80 objects across eight categories, each with images and masks at inclination 090 and azimuth 000, 090, 180 and 270. These are labeled positions. No ETH image was decoded or scored. No claim of calibrated angular precision.

Use only the original ALOI development set. Compare original CLS and [block 6 mean at weight 0.5](early_mix.md) with original majority endpoints, centered endpoints and constant endpoints. For each view separately preserve original validity and set centered endpoints to 0.5 plus or minus half the original normalized distance between the endpoints. Constant endpoints are both 128/255 for exact byte decoding. Thus height, midpoint and both endpoint discrepancies contribute zero on valid pairs for the constant arm. Refit both heads and gates using the same recipe on each arm, apply the same transform across setup, fit, support, calibration and test. No query sees an enrollment's dimensions to perform centering. Check both controls, ranks and paired decisions, first and rolling counts, both errors and 64 bytes.

This isolates two bounds bytes. The remaining cues may still reveal scale. A drop would flag an unreliable shortcut for transfer, without predicting performance on ETH-80. No completed holdout or unused ALOI identities.

## Results

[Runner](position_check.py) and [panel counts](position-check.csv). Both controls reproduced. The gallery record remained 64 bytes, all other record fields matched and the four derived discrepancies vanished on usable constant comparisons.

| DINO | Bounds | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Rank one | Unfamiliar /99120 | False pairs /2568720 |
|---|---|---:|---:|---:|---:|---:|---:|
| CLS | Original |114|7|15722|18143|894|9702|
| CLS | Center |109|4|14586|18028|864|10384|
| CLS | Constant |93|5|12840|17963|808|12694|
| Block 6 half | Original |114|9|15767|18179|862|10032|
| Block 6 half | Center |108|2|14365|17962|886|10010|
| Block 6 half | Constant |89|8|12643|17949|1256|13662|

Centering lost 1136 net correct accepts with CLS and 1402 with local features. With constant bounds, CLS still ranked the correct identity first 17963 times (97.20%). Among those leaders the raw and confidence checks rejected 1660 and 3463 respectively, up from 1064 and 1357. The net loss of 2882 hits breaks down into 180 fewer correct leaders and 2702 additional rejections. Simply admitting more candidates risks lookalike errors. In panel 2 the constant local model already accepted 1156 of 33040 unfamiliar probes.

The local addition did not offset the sensitivity. The fixed-camera result should not be generalized to centered crops. The test changed the endpoint inputs throughout fitting and scoring while keeping image content fixed. It does not measure physical camera motion. No ETH-80 scoring.
