# Learning separate neural maps for enrollment and query

Two agent reviews before scoring. [Cross-view CCA](https://arxiv.org/abs/1607.02204) motivates a linear adaptation to the role asymmetry of a two-view record and single side query. Unlike [alignment](side_alignment.md), both maps can suppress directions. Use [assisted full](kiss_metric.md) control, training mean, 2026 projections, Lab bytes, smooth fitting at start zero, raw cap 823/411840 and confidence above all absent calibration winners. Same first and rolling 22-entry galleries, six original and four extra development panels, both measured quarter turns. Require >=85% correct accepted and both errors <1% within 64 bytes. No fresh validation.

Fit maps on 240 training IDs with four starts plus 48 reference IDs with start zero. Give each ID unit mass divided equally among starts and sides. Within each training panel and start, separately center repeated unit pooled enrollment vectors and unit side queries after global training centering and normalization. No panel information at inference. Whiten each role with ridge 1 or 10 times its own trace per dimension. SVD of whitened cross covariance gives U, correlations and V. Weight canonical coordinates by square roots of correlations above 1e-10, rotate both back with U transpose and match each role's map Frobenius norm to the KISS root. Use alone or average with that root. Fold into the existing projections. Record effective dimensionality, bit balance and check canonical alignment, control parity and suffix preservation. Expect stronger ridge blends to generalize better given limited IDs and correlated starts. These arms also use additional training views relative to control.

## Results

[Code](canonical.py), [counts](canonical.csv), [spectrum](canonical-spectrum.csv), [training bit balance](canonical-balance.csv). Removed a stale single-map entry that stopped dispatch before scoring. Control reproduced exactly. All suffix, size and alignment checks passed. No constant training bits. Increasing ridge reduced effective dimension from 190 to 87 for DINO and 175 to 88 for SigLIP.

|Arm|Original hits /11088|Extra first hits /704|First unknown /2392|Extra rolling hits /68112|Rolling rank one|Unknown /251432|False pairs /6961856|
|---|---:|---:|---:|---:|---:|---:|---:|
|Assisted full|9291|475|17|39032|66046|1600|33286|
|CCA 1|9507|431|13|34568|64882|1654|27874|
|Blend 1|9441|467|17|38283|65979|1754|33638|
|CCA 10|9149|459|13|37728|65226|1656|35222|
|Blend 10|9247|471|15|39000|65612|1652|36652|

No wrong known accepts. CCA 1 reached 85.74% with 13/10080 unfamiliar and 1408/454608 false pairs on the original groups, but lost 4464 accepted hits across extra groups. The closest blend lost 32 overall, gaining 280 stool and 14 planter decisions while losing 210 pillow and 116 fixture decisions. Even the control accepted just 3961/21296 pillow decisions. No replacement. Correlated galleries, reused development products and differing numbers of training views limit interpretation. No independent validation.
