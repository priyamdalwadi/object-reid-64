# Adding 12 training products per target category

Two reviewers approved this development comparison. [Few-shot adaptation](https://proceedings.neurips.cc/paper_files/paper/2017/file/21c5bba1dd6aed9ab48c2b34c1a0adde-Paper.pdf) motivates testing a small amount of labeled data from each target category. Here the shared logistic verifier alone is adapted. No adversarial training. These categories are now represented in training.

Verify [original smooth transfer](fixed_transfer.md) and 48 reference spins in disjoint transitive product families. Keep all 387 extra evaluation objects, the original evaluation groups, training means, scaler, projections, 64-byte packing, and L2 penalty of squared non-intercept weights divided by 960. Add reference training groups with 12 objects each. Keep each side query and take log-mean-exp over its 11 within-group nonmates versus 39 for original groups. Average positive and negative losses equally. Compare baseline, equal weight per query (one sixth reference mass), and equal per panel (40 percent reference mass). Verify gradients and baseline.

Recalibrate both gates on only the six original calibration groups. Report original and extra counts, per-category behavior and [separate hindsight bounds](gate_limit.md). A smaller pool can underrepresent difficult negatives even after normalization. Calibration omits the new categories. No independent validation or category-specific threshold fitting.

## Results

[Decisions and diagnostic limits](richer-training.csv), [coefficients, gates and optimizer checks](richer-training-fit.csv). All 48 references were separate families under the metadata audit, with no image hash collisions. The original counts, ceilings and calibration thresholds reproduced. Gradient errors stayed below 1e-10.

| Reference mass | Original hits /11088 | Original unfamiliar /10080 | Original false pairs /454608 | Extra hits /17028 | Extra unfamiliar /62858 | Extra false pairs /1740464 |
|---|---:|---:|---:|---:|---:|---:|
| None |9218|13|1452|9593|596|8514|
| One sixth |8163|2|1408|8791|369|9218|
| 40% |7261|2|1100|8019|330|9350|

Extra first-gallery hits also fell from 114/176 to 105 and 100. Both adaptations eliminated the seven rolling wrong known accepts but hurt recognition in each extra category. The raw cutoff rose from 0.086 to 0.460 and 0.740 on the respective refitted logit scales. Correct extra rankings also fell from 16719 to 16588 and 16458. Threshold changes alone cannot account for the decline.

At 40% weight, rolling unfamiliar accepts dropped from 319 to 146 for stools and 200 to 43 for planters but increased from 73 to 141 for pillows. Pillow pair errors rose from 2420 to 4334. Even the individual retrospective ceilings missed all four extra targets. Reject both training changes. This does not test learning a new visual representation or adapting calibration.
