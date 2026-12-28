# Comparing identical compressed color histograms

Both reviewers approved ten development comparisons inspired by [Vedaldi and Zisserman](https://www.robots.ox.ac.uk/~vgg/publications/2011/Vedaldi11/vedaldi11.pdf). Use [setup24 and expanded48](binning.md) once each with identical per-fold palettes and enrollment digits across five rules. No independent gallery access.

Let p be the squared unit-normalized decoded digits and q the continuous query frequencies. Compare B = sum sqrt(p q), 1 - sqrt(1 - B), 1 - log(1 + 20(1 - B))/log(21), sum min(p,q), and sum 2pq/(p+q). Zero denominators contribute zero. Clip B into [0,1] for transforms. Empty histograms give zero similarity. Unchanged invalid policy. The first three rank color alone identically but change the contribution to fusion. Near-equal vectors may amplify quantization jitter. Intersection and chi-square may penalize erased colors.

Apply the same rule to fitting, setup, reference, calibration and evaluation comparisons. Refit ID30, two-way offsets and first-gallery 24 and half-gap gates for each. Verify both controls and unchanged encoding. Report paired changes, ties, errors and first and rolling panels. Development only.

## Results

[Runner](kernels.py) and [counts including gains, losses and ties](kernels.csv). Run from CameraLab after the binning study. Both BC controls reproduced across all panels. Same palettes and digit arrays checked, with serialization checks in the comparator. No valid top-score ties. Only the 48-bin intersection accepted a wrong enrolled identity (four exposures).

| Palette | Similarity | First hits /132 | First unknown /708 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 | Unknown by panel, each /33040 |
|---|---|---:|---:|---:|---:|---:|---|
|24|BC|110|9|15235|1066|11264|435, 166, 465|
|24|Hellinger complement|109|7|15204|880|11462|272, 113, 495|
|24|Log|109|7|15227|907|11858|240, 43, 624|
|24|Intersection|109|8|14868|843|11880|276, 42, 525|
|24|Chi-square|110|9|15179|961|11616|402, 101, 458|
|48|BC|109|7|15032|877|11154|291, 156, 430|
|48|Hellinger complement|108|6|14798|699|10956|208, 82, 409|
|48|Log|107|6|14589|650|11242|162, 72, 416|
|48|Intersection|104|6|14115|644|11660|243, 23, 378|
|48|Chi-square|108|7|14745|692|12078|224, 67, 401|

The 24-bin log arm gained 261 and lost 269 correct accepts. It added 189 and removed 348 unfamiliar accepts versus its BC control. Despite passing both aggregate error budgets it worsened the third panel to 624/33040. The 24-bin Hellinger arm improved the aggregate unknown count further at a cost of 23 additional hits versus log. Every rule exceeded the unfamiliar budget on the third panel. No rule reached 15708 rolling or 113 first hits. All comparisons reuse development objects, with no independent verification.
