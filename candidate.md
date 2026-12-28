# Physical candidate score normalization

Two reviewers approved this development test. Following [cohort normalization](cohort.md) and [adaptive score normalization](https://ieeexplore.ieee.org/abstract/document/10890182), ask whether some candidates score well against unrelated objects. Reproduce the [ID30 model](warp.md) on native inputs with training-only aspect augmentation. Keep both learned maps, the scorer and the 64-byte record fixed.

Use the two side probes of each of the twelve disjoint setup objects. They also set role means, so these are correlated and setup-dependent. Score them directly against each candidate with the original scorer. Before ranking, subtract 0.25 or 0.5 times the mean, maximum or mean of the four largest eligible setup image scores. Both sides may be selected. Equal values are interchangeable. If fewer than four scores are usable apply zero offset. Keep invalid comparisons invalid. No persistent candidate offsets, only the packed record and shared setup inputs. Report support memory, coverage and overhead.

Refit the same first-gallery thresholds separately for each adjustment, using adjusted scores for both pair and unfamiliar errors. Reject ties. Report rank changes, both directions and large width changes as before. A small cohort can wrongly suppress genuine objects similar to references. No reserve access.
