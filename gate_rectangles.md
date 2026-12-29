# Can category-dependent cutoffs rescue corrected scores?

[ROC operating points](https://www.sciencedirect.com/science/article/pii/S0031320317301073) and [prior confidence limits](category_limit.md) motivate an exact retrospective test. Two reviewers approved. Reproduce every [cyclic](probe_gallery.md) control count. For rolling searches maximize correctly accepted known winners under the strict unfamiliar cap per fold and separately pooled. Count all known probes, including rejections and incorrect rankings. Group by fold, then refine successively by category, thin query (crop width less than half height), enrollment start. Omit empty groups. Preserve unique winners and 64-byte inputs.

Compare the calibrated raw threshold with free confidence, both cutoffs optimized subject to <1% raw nonmate passes within each group, and both optimized ignoring pair cost. Enumerate attainable rectangles with whole ties including reject-all. Allocate the unfamiliar cap once by integer dynamic programming. Check small brute force, prior fold optima, and dominance of the pair-relaxed case. The fixed screen is checked for pair feasibility at scope level. Local caps are stricter than pooled and refinement may lower that optimum. The last case is an upper bound on grouped two-cutoff rules, even with evaluation labels. Start information may be unavailable and small cells can overfit. No decision rules exported. No new validation. Require >=85% and <1% for both errors at measured +/-90 degrees.

## Results

[Scope bounds](gate-rectangles.csv), [cell checks](gate-rectangles-cells.csv). Prior control counts, both published fold optima, nesting checks and randomized brute force passed. Restricting each cell to <1% wrong pairs attained the same best hit counts as ignoring pair cost in every reported scope. Thus the two-cutoff pooled optimum here is exact. Fixed raw passes were 6666/3447136. Pooled unfamiliar limit 916/91672, target 57896/68112 hits.

|Available grouping|Cells|Fixed raw|Both free with local caps|Fold 0 separately|Fold 1 separately|
|---|---:|---:|---:|---:|---:|
|Fold|2|53465|55677|27371|28084|
|Add category|8|54646|57442|28642|28514|
|Add query width/height below .5|16|55676|58629|29434|29160|
|Add enrollment start|56|57645|60532|30187|30182|

Category alone fell 454 hits short even with privileged labels. Adding measured crop proportions allowed 733 hits above target in hindsight. Separate fold requirements were 29172 and 28724. Both raw and confidence gates must be reconsidered in these partitions. Small cells, repeated participants and optimizing on the outcomes make this an optimistic diagnostic only. Cell checks apply the absent budget within each individual cell so their optima generally do not sum to the pooled result. No evaluation cutoffs were saved.
