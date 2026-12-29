# Can edge and fine texture coexist in 64 bytes?

[Compact color and texture descriptors](https://www.ee.columbia.edu/~sfchang/course/spr/papers/MPEG-7colortexture.pdf) and the [Haar replacement](haar_ratio.md) motivate keeping both. Both agents reviewed before execution. Compare archived 184 DINO signs, 168 with two padding bytes, and 168 with four Haar nibbles. Keep the original centroid bank computation, renormalize the 168 query prefix and preserve all bytes outside offsets 21 and 22. Refit all eight excluded models. Padding and dual use identical raw scores and rankings. No prior holdouts.

Re-extract [Haar](haar_ratio.md) with unsupported ratios missing. Average available opposing valid byte codes after mapping back to log2 units. Clip to [-2,1], round to 15 uniform levels numbered 1 to 15, 0 missing. Count missing and clipping by angle and thinness. Four winner features use log1p of absolute differences in level units between unrounded decoded query and enrolled values, log(5) when missing. Four more compare winner distance minus runner distance on common supported bands only, otherwise zero. Append to existing standardized aspect inputs in the same blended verifier. No new interaction terms. Check serialization, order invariance, and common-cutoff eligibility.

Report original grouped ID calibration, plus dual at the padded raw floor with confidence strictly above third highest eligible unfamiliar calibration spin peak. Compare paired hits and errors with both controls and report separate label-aware two-threshold ceilings. Same first and rolling searches on development products, +/-90, >=85% accepted, both errors <1%. Loss of neural signs may outweigh benefits.

## Results

Run edge_extract.py then edge_haar.py from CameraLab after haar_extract.py and neighbor_cache.py. All eight controls matched archived counts. [Coverage](edge-support.csv) counts both orders for opposing pairs. Of 27936 per-image bands, 1196 were missing and 1072 had neither opposing view available. Of those 1072, 545 occurred in thin views. There were 232 pooled clipping events. Serialization and reversal checks passed. The two unused bytes in the padding control are ignored by both prediction stages. Zeroing them gave identical baseline features. The 168-bit models shared raw scores, winner order and pair decisions at a common cutoff.

[Paired outcomes](edge-haar.csv) and [retrospective bounds](edge-haar-bounds.csv). First denominators are 1408 known, 1688 unfamiliar and 66704 wrong pairs. Rolling denominators are 68112, 91672 and 3447136. The fixed variant uses the padded raw floor with its own third-peak confidence threshold. This also changes the confidence cutoff convention relative to joint calibration, so it cannot isolate the effect of texture alone.

|Record|First correct / unfamiliar / pairs|Rolling correct|Unfamiliar|Pairs|Wrong known|Hindsight first / rolling|
|---|---:|---:|---:|---:|---:|---:|
|Original|1175 / 48 / 181|56141|2987|7876|145|1177 / 52885|
|Padding|1177 / 48 / 177|56216|3014|7788|137|1177 / 52816|
|Dual|1151 / 45 / 226|54158|2023|11110|89|1180 / 52682|
|Dual fixed raw|1179 / 49 / 177|56394|3105|7788|195|same dual scores|

Reject this change. Jointly calibrated dual gained 773 correct decisions and lost 2756 against original. It prevented 1103 unfamiliar accepts but added 139. Against padding, 711 gains and 2769 losses accompanied 1113 prevented and 122 added. Pillows alone lost 2006 net correct versus original. The relaxed and local-cap hindsight bounds agreed in every scope. Even with evaluation labels the dual rule falls 5214 hits short of the 57896 needed at no more than 916 unfamiliar accepts. Repeated development galleries share images. No independent test used.
