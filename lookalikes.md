# Learning to reject lookalikes

Two agents reviewed these four training arms before scoring. [Sampling Matters](https://arxiv.org/abs/1706.07567) shows that the negative distribution matters in retrieval. [Batch-hard triplets](https://arxiv.org/abs/1703.07737) emphasize difficult negatives, [lifted structured embedding](https://arxiv.org/abs/1511.06452) aggregates negative similarities smoothly, and [Proxy Anchor](https://arxiv.org/abs/2003.13911) learns class representatives. We test negative selection and aggregation on a shared match function. Proxies for known identities would not be available for every new instance. This is not a reproduction of those networks.

## Fixed development protocol

Use only the previously studied [ABO](abo.md) opposite cache. Verify distinct spin IDs, source hashes and metadata families via item, model name or number and linked images. Sort by SHA256 of the exact spin string within each of six 122-object panels (three chair panels, tables, sofas, lamps). First 40 train, next 40 calibrate and last 42 evaluate. No members shared between roles. Use catalog spin labels for 0 and 180 enrollment and both 90 and 270 queries. These are product listings, not a fresh physical validation. Never reopen either physical holdout. No raw position or absolute height.

Keep [record64](record64.py) with opposing mean, 32 DINO sign bytes and 16 SigLIP sign bytes, 16 Lab profile bytes. Recompute means over all training views and generate each projection with NumPy seed 2026. Fit a shared linear logistic match head on the 15 existing comparisons, standardize on all fit comparisons only. Balance positive and negative terms equally and average per query. Use L2 penalty 0.5/480 times squared weights excluding intercept. Compare all 239 nonmates, 39 within-panel, four highest scoring distinct within-panel nonmates from the within fit (same training rows, stable ties by hash order), and softplus of log-mean-exp of all 39 within-panel logits at unit temperature. No evaluation mining. Check gradients and convergence. The hardest examples may be visually indistinguishable variants.

For each arm calibrate pooled over 40 cyclic galleries per panel with 22 enrollments. Independently allow 0.4% of 411840 nonmate scores and 0.85% of 8640 unfamiliar top plus half-gap scores. Place gates just above first over-budget value. Apply both, reject ties, report first and all 42 cyclic shifts on held roles and every panel. Each evaluation gallery has 44 known queries, 40 absent and 1804 wrong pairs. Report gains and losses relative to mixed. The targets remain at least 85% correct accepted, under 1% for each error and 64 bytes per enrollment. Repeated shifts are dependent. Only the comparator is trained, encoders stay frozen.

## Pre-score split amendment

The metadata audit over the complete catalog connected 732 different spins into 682 conservative components. All 2928 image hashes are distinct. Seven repeated components involve chair listings. Global joins can chain unrelated products via other categories even when original category-only screening kept them separate. Empty fields are ignored and brand alone is not a key. Component membership is not proof of physical identity.

Both reviewers checked the correction before scoring. Place each repeated family in the original role of its globally lowest-hash member. Fill residual roles in train, calibration, evaluation order with remaining singletons sorted by hash per panel. Keep hash order within roles. All capacities fit. 92 assignments changed. The 240/240/252 spins now cover 192/239/251 families with zero shared families across roles. Report any evaluation within-family nonmates separately while keeping them in the main results. SHA256 of space-separated panel-major ordered spins is bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03.

## Results

[Training and evaluation](lookalikes.py) after [input audit](look_data.py), run from CameraLab with opposite.npz, ABO metadata and source images. [Per-panel counts](lookalikes.csv) and [fit diagnostics](lookalikes-fit.csv). All four heads converged, maximum gradient below 2.3e-8 and finite difference error below 1e-10. No within-family nonmate comparisons occurred inside evaluation galleries. The two related evaluation listings occur in separate panels.

| Training negatives | First hits /264 | First unknown /240 | Rolling hits /11088 | Unknown /10080 | False pairs /454608 |
|---|---:|---:|---:|---:|---:|
| Mixed |257|7|10722|206|2332|
| Within |259|7|10789|214|2398|
| Four hard |260|5|10830|207|2574|
| Smooth |261|6|10886|215|2464|

Both hard and smooth ranked every enrolled rolling query first. None accepted an incorrect known ID. Smooth gained 164 net correct accepts versus mixed but added nine unfamiliar accepts. Its worst recognition panel was sofas (1715/1848), and tables had 73/1680 unfamiliar accepts. Every method exceeded 1% unfamiliar accepts in first and rolling galleries. These are same-category catalog results on previously examined objects, not a new independent pass.
