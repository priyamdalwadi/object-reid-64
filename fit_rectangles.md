# Can training approach the category and shape bound?

[Covariate-specific thresholds](https://www.pure.ed.ac.uk/ws/portalfiles/portal/221875466/STS839.pdf) motivate testing the [diagnostic](gate_rectangles.md) without evaluation cutoffs. Two reviewers approved. They expect instability with few distinct products. Use the opposite development half for fitting gates, with [group-deleted query shifts](cross_gate.md) only for fitting queries. Banks, metric and other training products' targets still have indirect exposure. Use normal full-fit shifts for outer evaluation. No evaluation labels, angle or product metadata at inference, except gallery category set at setup.

Compare cyclic against pooled, category and category plus query crop width/height below .5. Train two cutoffs per group maximizing total correct hits over all starts and shifts under strict <1% pair cost per group and pooled unfamiliar <.5% (primary) or <1%. Allocate exact integer budgets with [rectangle curves](gate_rectangles.py). Sort group keys and favor lower allocations to later groups on ties. Use gate_sweep tie rules within group. Compare direct and halfway interpolation with original calibration thresholds (primary category plus thin, .5% budget, halfway). Reject-all stays reject-all. Missing cells use original. Check training costs again after interpolation. Do not retune.

Report distinct unfamiliar sources and paired changes per category and thinness. First and rolling, 387 reused development products, 64 bytes, >=85% accepted at +/-90, both errors <1%. Development only.

## Outcome

Run fit_rectangles.py from CameraLab after cross_gate. [Decisions](fit-rectangles.csv), [fit gates and counts](fit-rectangles-fit.csv), [distinct identities](fit-rectangles-ids.csv), [paired decisions](fit-rectangles-paired.csv). Control reproduced. Direct training solutions matched the exact optimizer and satisfied both training caps. Every halfway solution exceeded the fitting unfamiliar budget in both folds. All fitting cells still passed the pair cap after interpolation.

First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. IDs count distinct absent sources with at least one false accept out of 387. The .5 and 1 labels indicate the fitting unfamiliar limit in percent, encoded as 200 and 100 in the CSV arm field.

|Rule and limit|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|IDs|
|---|---:|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|58224|1627|6666|46|54|
|Pool .5 direct|1089 / 3|51625|550|1782|14|20|
|Pool .5 half|1168 / 10|55900|1115|3630|20|39|
|Pool 1 direct|1166 / 16|55906|1264|3036|47|41|
|Pool 1 half|1204 / 20|57720|1579|4532|39|51|
|Category .5 direct|1144 / 16|53922|1217|3014|26|32|
|Category .5 half|1195 / 22|57011|1580|4378|45|44|
|Category 1 direct|1205 / 23|57635|1793|3608|89|46|
|Category 1 half|1220 / 24|58627|1933|4774|73|57|
|Thin .5 direct|1163 / 17|55004|1318|3212|47|34|
|Thin .5 half|1208 / 19|57573|1604|4510|26|47|
|Thin 1 direct|1212 / 25|57897|1882|4774|104|49|
|Thin 1 half|1228 / 22|58984|1999|5258|73|59|

Primary thin .5 half gained 739 and lost 1390 correct hits, prevented 360 unfamiliar accepts and added 337. Pillow unfamiliar accepts fell from 946 to 709 while the other categories together increased from 681 to 895. Thin 1 direct fit 60687 hits with 915 unfamiliar accepts across both training halves. On the opposite products it cleared the recognition target by one hit but exceeded the pooled unfamiliar allowance by 966. Only pool .5 direct kept both errors below 1% rolling and lost 6599 correct hits versus cyclic. The grouped hindsight result does not transfer. These correlated development searches provide no new independent pass.
