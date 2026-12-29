# Shape bits from neural agreement instead of appearance

Both agents reviewed this development trial. [Quality-aware scoring](https://openaccess.thecvf.com/content/WACV2023/papers/Terhorst_QMagFace_Simple_and_Accurate_Quality-Aware_Face_Recognition_WACV_2023_paper.pdf) motivates testing sensitivity to precision of the existing [agreement correction](uncertainty.md). Reuse [breadth](breadth.md) exactly except keep all twelve appearance bytes. Reproduce native and use the same three shapes and zero padding.

For each original cosine byte derive the existing divisor max(0.5,sqrt((1+cosine)/2)). Round 6 times (divisor minus 0.5) to nearest even. Store two such 2-bit indices then three 4-bit shape digits in bytes 56 and 57. Decode factors as 0.5 plus index divided by 6, use directly once and clip corrected neural similarities to [-1,1]. Index zero is valid. Missing records remain all zero. Recompute all supports, heads and gates. Verify exact packing, factor occupancy, score saturation, rank switches and changes from native and padding. Quantization may degrade scoring more than shape helps. No reserve use or selection by flagged pairs.

## Results

Run [coarse_codec.py](coarse_codec.py) from CameraLab after breadth. [All counts](coarse.csv), [factor and saturation audit](coarse-quality.csv). Both native controls reproduced. The two-byte block round-tripped and padded shape distances stayed zero. Level counts describe prospective quantization for native and actual quantization otherwise. No eligible enrollment used the lower two levels. DINO used levels 2 and 3 for 56 and 361 records, SigLIP for 66 and 351. SigLIP saturation rose from 2 to 17 of 116206 valid comparisons. The PP16 and GP16 padded controls changed 25 and 35 rolling known winners respectively.

| Code | Shape | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Wrong known |
|---|---|---:|---:|---:|---:|---:|---:|
|PP16|native|113|6|15636|884|9284|15|
|PP16|pad|112|8|15334|793|10208|0|
|PP16|relative|111|8|15336|835|9812|15|
|PP16|region|112|11|15270|999|9504|0|
|PP16|absolute|113|10|15284|955|9108|15|
|GP16|native|113|13|15815|1067|10494|15|
|GP16|pad|111|11|15367|936|10186|0|
|GP16|relative|111|11|15430|944|10120|0|
|GP16|region|111|13|15460|1238|10472|0|
|GP16|absolute|113|14|15575|1114|10032|0|

Relative width restored two PP16 hits versus padding after losing 302 to factor quantization. Absolute width restored 208 GP16 hits after losing 448, increasing unfamiliar accepts by 178 versus padding. No alternative reached 15708. Retain the original records. Concentration in two levels suggests fitting nonuniform levels from training alone before spending those bits on width. No independent data or hardware claim.
