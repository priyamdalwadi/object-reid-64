# Do individual signs separate the nearest wrong products?

[Weighted hash retrieval](https://ieeexplore.ieee.org/abstract/document/6365824) motivates learning bit importance. Both reviewers approved. Retain [cyclic](probe_gallery.md) ranking, corrections and 64 bytes. Each score feature is a unit projected query coordinate after centroid subtraction times its corresponding +/-1 enrolled sign. Center the products across bits separately in each branch (primary, penalty 1), or leave both branch means available. Test L2 coefficients 1 and .1 with half squared norm.

Fit on 252 original training-use products and opposite half across starts with total weight 252, balanced sources and equal ID mass within each. Mine one strongest primary nonmate within each training panel, first index for ties. No use of the observed error list. Use intercept-free logistic loss on genuine minus rival residual plus original secondary score difference. Keep the primary winner and gap fixed. Apply the residual only to the winner's confidence. Check candidate difference reconstruction, control parity, rank, gradients and score shifts. Jointly recalibrate both gates. Reviewers warn that ordering within pairs may not predict rejection and branch means duplicate cosine cues. Same >=85% measured +/-90, both errors <1%, first and rolling, development only.

## Results

[Counts](bit-rival.csv), [gates](bit-rival-audit.csv), [score shifts](bit-rival-shift.csv). Zero reproduced. Raw false pairs remained 6666/3447136 rolling and 132/66704 first. Suffix 10 denotes penalty 1 and 1 denotes .1.

|Variant|First hits /1408|First unfamiliar /1688|Rolling hits /68112|Unfamiliar folds /46632 and /45040|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|Cyclic|1208|19|58224|877 + 750|46|55455|
|Center10|1208|18|58133|859 + 752|46|55449|
|Center1|1193|18|56859|732 + 687|37|55304|
|Free10|1205|20|57983|861 + 709|23|55476|
|Free1|1178|18|56169|651 + 635|48|55172|

Primary mean score changes for correctly ranked genuine vs unfamiliar winners were -.012 vs -.030 in fold 0 and -.009 vs -.027 in fold 1. Only 16 unfamiliar accepts were saved, losing 91 genuine hits. Allowing branch means with penalty 1 saved 57 and removed 23 known errors at a cost of 241 hits. All variants failed both rolling unfamiliar constraints. Repeated development observations only.
