# Could personalized thresholds or perfect rejection on a few IDs suffice?

Two reviewers approved this hindsight diagnostic. [User-specific biometric thresholds](https://cse.msu.edu/~rossarun/pubs/RossUserSpecific_ICIP02.pdf) motivate a test of whether some winning templates consistently require stronger evidence. No per-ID parameters or test thresholds will be exported.

Replay [assisted full](kiss_metric.md) on the same 387 extra development products, four starts and rolling 22-entry searches with single +/-90 degree probes, ranking and 64-byte codes fixed. Compare the 1441/411840 calibration floor from [visibility](visibility.md) and separately the least restrictive global raw floor permitted by the strict pair budget using evaluation labels. Preserve full denominators and reject tied winners.

Hold confidence at top plus half gap. Compute minimum unfamiliar accepts at ceil(0.85 times known) correct hits, or mark infeasible. Also maximize hits at the strict unfamiliar budget. Compare pooled threshold with an independent cutoff per winning object and then per object and starting orientation. Exact integer dynamic programming over counts, whole ties and reject-all, checked against brute force on small tied examples and nested feasibility. Wrong known accepts cannot earn hits. This is an optimistic limit, not a proposed system. Angle-specific cutoffs have privileged information.

At the tightest pooled confidence cutoff retaining 85%, order winning IDs by unfamiliar error count (first manifest position breaks ties). Report the minimum number needing a perfect unfamiliar-only veto to meet budget and how many correct hits are lost by simply blocking the same IDs without reassignment. Repeated galleries and retrospective selection preclude inference about new objects. A concentrated tail at strict calibration may become widespread at high recall.

## Results

All fixed controls reproduced. Exhaustive tests verified 64 small grouped cases across multiple targets including ties, empty groups and infeasible targets. The target is 57896/68112 correct, at most 2514/251432 absent accepts. Minimum errors and maximum hits in each row are separate optimizations. Raw passes were 46156/6961856 at calibration and 69608/6961856 in hindsight.

|Raw floor|Confidence cutoff|Minimum unfamiliar at 85%|Maximum hits below 1% unfamiliar|Recognition ceiling|
|---|---|---:|---:|---:|
|Calibrated|Shared|25013|42408|62.26%|
|Calibrated|Per object|7156|55857|82.01%|
|Calibrated|Per object and start|3344|57549|84.49%|
|Hindsight|Shared|22477|42408|62.26%|
|Hindsight|Per object|3171|57348|84.20%|
|Hindsight|Per object and start|827|59462|87.30%|

Only the most permissive diagnostic clears both limits. It uses the evaluation labels twice, on the raw floor and on separate confidence thresholds for each object and starting orientation. It cannot substantiate the recognition goal. In particular, one fixed cutoff per identity across all starts still fails even with the hindsight raw floor. These limits concern the current scores and fixed confidence formula only.

At the calibrated floor the pooled cutoff retaining 57906 correct accepts also produced 579 wrong known accepts and 25013 unfamiliar accepts spanning 175 winning IDs. The top three IDs accounted for only 1415 of these unfamiliar accepts. A perfect unfamiliar-only veto needs at least 107 winning IDs to reduce that count to 2481 or fewer. Blocking those entire IDs would leave only 40167 correct. With the hindsight floor the analogous number is 105 of 194 offending IDs. The earlier [concentration finding](spin_errors.md) used different scores and a much stricter confidence operating point.

The gap between per-object and per-start results motivates using information about the specific enrollment views. The size of that gap is optimistic because each start has fewer examples. Any proposed estimator needs disjoint products and cannot consume query labels, evaluation angles or additional per-object storage.

Run [template_veto.py](template_veto.py) after visibility from CameraLab. [Exact limits](template-limits.csv) and [veto counts](template-veto.csv). Reused development listings and dependent searches only.
