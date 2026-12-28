# Physical candidate score normalization

Two reviewers approved this development test. Following [cohort normalization](cohort.md) and [adaptive score normalization](https://ieeexplore.ieee.org/abstract/document/10890182), ask whether some candidates score well against unrelated objects. Reproduce the [ID30 model](warp.md) on native inputs with training-only aspect augmentation. Keep both learned maps, the scorer and the 64-byte record fixed.

Use the two side probes of each of the twelve disjoint setup objects. They also set role means, so these are correlated and setup-dependent. Score them directly against each candidate with the original scorer. Before ranking, subtract 0.25 or 0.5 times the mean, maximum or mean of the four largest eligible setup image scores. Both sides may be selected. Equal values are interchangeable. If fewer than four scores are usable apply zero offset. Keep invalid comparisons invalid. No persistent candidate offsets, only the packed record and shared setup inputs. Report support memory, coverage and overhead.

Refit the same first-gallery thresholds separately for each adjustment, using adjusted scores for both pair and unfamiliar errors. Reject ties. Report rank changes, both directions and large width changes as before. A small cohort can wrongly suppress genuine objects similar to references. No reserve access.

## Setup results

[Runner](candidate.py), [counts and gate values](candidate.csv), [support costs](candidate-cost.csv). Control counts reproduced. All valid records used all 24 probe images. Storing the fixed side features, geometry, photometry, patch projections and validity flags takes 158424 shared bytes. On this PC, computing the reference scores and offsets for 140 records took 2.1 to 3.1 ms in a single batch after extraction. Recomputing per query for a 22-object gallery costs 528 extra comparisons. Timings are not edge measurements.

| Offset | Weight | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | First rank /18480 |
|---|---:|---:|---:|---:|---:|---:|---:|
| None |0|104|11|13920|954|5016|18107|
| Mean |0.25|105|8|13905|868|4708|18121|
| Mean |0.50|104|6|13834|705|4840|18090|
| Maximum |0.25|105|7|14158|701|4048|18064|
| Maximum |0.50|103|6|13848|662|4026|17993|
| Top four |0.25|106|8|14243|864|3982|18103|
| Top four |0.50|103|6|13975|700|3476|18041|

Maximum at 0.25 gained 332 hits and lost 94. Unfamiliar accepts fell to 240, 207 and 254 per 33040 in the three panels. There were no accepted wrong known decisions. The top-four variant at 0.25 had more hits but 342 unfamiliar accepts in panel zero. No arm met the 85% target.

## Follow-up on reference size and source

Both agents approved control, setup maximum and top four at 0.25, plus a 16-object fitting cohort (maximum and top four) and all 128 fit objects (maximum, top four and top sixteen). Freeze the smaller subset as every eighth entry starting at index zero in the original hash-ordered fitting list, after setup removal. Same 0.25 weight, native side probes under the final augmented mapping, identical gates refitted per variant. Use the highest k eligible image scores with stable ordering, both sides permitted, zero adjustment if fewer than k valid probes. Check candidate and cohort disjointness, shared bytes, repeated identities among selected probes, rank changes and errors. Fitting probes were used in map estimation. Changing source and size also changes the distribution of maxima. No reserve access.
