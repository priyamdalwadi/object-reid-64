# Training a shared transformation from side views to opposing views

[Orthogonal Procrustes](https://web.stanford.edu/class/cs273/refs/procrustes.pdf) minimizes the distance between two paired sets after an orthogonal transformation. Previous [nuisance removal](nuisance.md) discarded parts of the feature vector and used panel-specific references. Here fit one transformation per neural branch on the 240 training spins only, without references at inference. Two agents reviewed this development test.

Use the [fixed smooth comparison](fixed_transfer.md) including the original and four additional development panels. Replay unchanged baseline. For each neural branch use the original training mean and unit vectors. X contains both individual side views per ID. Y repeats the normalized mean of unit front and back embeddings twice. Use X and Y directly or subtract each matrix's own training panel means for fitting only. Form C = X transpose times Y in float64. Take U V transpose from the SVD of C plus identity times 0.25 or 1 times the sum of C singular values divided by 240. Do not require determinant one. Apply this map to centered unit query rows only, folded into the existing Gaussian projection. No labels, sign of rotation or panel means supplied at inference.

Check rank, norms, orthogonality, record equality, map movement, fit gains and original counts. Refit smooth head on the same training IDs as alignment and recalibrate on disjoint calibration IDs per arm. Report [hindsight limits](gate_limit.md) separately. In-sample alignment may inflate neural weights. The low-rank fit can capture category-specific shifts that fail on different objects.

## Results

[Counts and bounds](side-alignment.csv), [map diagnostics](side-alignment-fit.csv). The baseline matched all archived counts and thresholds. Enrollment bytes matched the original packing in every arm. The two centered cross matrices had rank 234 and both global matrices had rank 240. Maximum orthogonality error was below 4e-15. The global 0.25 fit improved mean training cosine from 0.870 to 0.912 for DINO and 0.908 to 0.929 for SigLIP. These are in-sample diagnostics.

| Map | Original hits /11088 | Original unfamiliar /10080 | Original false pairs /454608 | Extra hits /17028 | Extra unfamiliar /62858 | Extra false pairs /1740464 |
|---|---:|---:|---:|---:|---:|---:|
| None |9218|13|1452|9593|596|8514|
| Global 0.25 |9109|0|1452|9192|404|7546|
| Global 1 |9105|2|1496|9282|469|8030|
| Panel 0.25 |9111|2|1452|9340|452|7854|
| Panel 1 |9247|2|1452|9447|512|8272|

Global 0.25 increased correct extra rankings from 16719 to 16775 and eliminated all seven wrong known accepts. But it lost 401 net correct accepts. Every variant reduced accepted recognition on extra categories. First galleries likewise fell from 114 to 112 hits of 176. Even with individual hindsight gates, no extra panel reached the rolling target under either map design. The largest pillow ceiling was 1734/5324 with global 1. Keep the current baseline.

The query projections consume 2359296 extra shared bytes at float64, with no change to the 64-byte record. Folding the transformation into the projections keeps the count at 768 times 384 multiply-accumulates per query projection stage, now at higher precision. No device timing or energy claim.
