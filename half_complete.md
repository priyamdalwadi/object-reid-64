# Reflecting each visible half before encoding

[Symmetry completion](https://www.nature.com/articles/s41598-021-04501-3) motivates this heuristic. Our [flip study](mirror.md) transformed the whole image. Here fill the opposite side from each visible half of the centered foreground canvas separately. Two reviewers approved. Expect averaging with original descriptors to preserve more distinguishing asymmetry than completion alone. A reflected logo may create misleading evidence.

Use the original centered 448 crop (box center within half a pixel of the canvas center), pooled to 224. Split at column 112. For each half keep it and reflect into the other half. Count foreground pixels with minimum channel <235, flag smaller side below 10% of total or empty. Retain all. Average the two unit vectors per encoder and normalize. Verify swapping halves exchanges the two completions and preserves the mean. Never treat a transformation as a measured rotation or as an independent example.

Run [cyclic](probe_gallery.md) control, both DINO and SigLIP completed throughout, or unit-normalized equal fusion with original throughout (primary), including references. Also fuse for comparison queries only, preserving original bank, query offset inputs and enrollment. Refit smooth scores, offsets and gates as usual. Check 64 bytes, fixed appearance fields and paired changes by thinness, cost, calibration and hindsight. Same >=85% correct at measured +/-90 and <1% both raw and unfamiliar accepts. First and rolling, four starts, 387 development products, no fresh validation.

## Results

Run half_complete_extract.py then half_complete.py from CameraLab. [Decisions](half-complete.csv), [threshold audit](half-complete-audit.csv), [paired changes](half-complete-paired.csv). No empty halves. One of 6216 inputs had under 10% of foreground on one side. Checks passed including control replay, symmetry on the first batch, appearance bytes and unchanged query-only enrollment. The reflected pair took 143.4 seconds in batches including loading. On the RTX 2080 Ti, 30 warm synchronized single-input network calls after five warmups gave median / p90 of 16.25 / 16.35 ms for original and 25.18 / 25.59 ms for the reflected pair. Full fusion requires both. No edge timing or end-to-end latency claim.

First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136.

|Arm|First hits / unfamiliar|Rolling rank first|Accepted correct|Unfamiliar by fold|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|67104|58224|877 + 750|6666|46|55455|
|Query fusion|1190 / 31|66960|57454|1406 + 753|5214|137|53930|
|Complete|1149 / 15|67001|54379|901 + 510|3674|83|51388|
|Full fusion|1183 / 26|67084|57032|1132 + 634|3850|95|54771|

Primary fusion gained 1200 hits and lost 2392. It prevented 634 unfamiliar accepts and added 773. Thin crops lost 166 net hits while avoiding 19 net false accepts. Pillow false accepts fell from 946 to 802 but planter errors rose from 286 to 495. All three variants decreased ranking and accepted recognition. Even hindsight cutoffs missed the target. Do not adopt. These dependent searches do not establish a causal role for symmetry or a physical identity guarantee.
