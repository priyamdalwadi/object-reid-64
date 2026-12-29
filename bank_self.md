# Do training records match their own reference views?

[Neighbourhood Components Analysis](https://proceedings.neurips.cc/paper_files/paper/2004/file/42fe880812925e520249e808937738d2-Paper.pdf) motivates leaving out the current example. Two reviewers approved. The opposite development half trains both the reference bank and the query correction. For each opposite-half training product exclude all four of its own reference photos before softmax for its queries, for its enrollment, or both (primary). Compare [cyclic](probe_gallery.md). Rebuild each training candidate once and recompute search, gap and midpoint targets. Check original arithmetic, zero excluded weight and normalization. Inspect self mass tails, start and paired outcomes. Expect largest changes for cardinal probes.

Keep original training sources, metric, heads, bank at inference and every evaluation input fixed. The same identities still influence metric learning and other training products. This isolates direct bank overlap. Refit query ridge .1 and jointly recalibrate as before, check ranking and both fold budgets. Measured +/-90, 64 bytes, >=85% correct accepted and both errors <1%. Previously examined development products only.

## Results

Run bank_self.py. [Counts](bank-self.csv), [cutoffs](bank-self-audit.csv), [paired changes](bank-self-paired.csv), [self weights](bank-self-mass.csv). The original arithmetic and control reproduced. All masked weights were zero. On cardinal then oblique inputs, mean own-view attention was .731/.676 DINO and .883/.841 SigLIP for queries, .629/.587 and .802/.766 at enrollment.

|Exclude own views from|First hits /1408|First unknown /1688|Rolling hits /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Neither|1208|19|58224|877 + 750|6666|46|55455|
|Query|1240|43|59854|1221 + 1371|10868|63|55529|
|Enrollment|1232|37|59425|1165 + 1255|9218|69|54894|
|Both|1240|44|59821|1182 + 1404|11792|69|54691|

Excluding both added 1650 and lost 53 genuine hits but added 959 unfamiliar accepts without preventing any. The rise in recognition reflects a more permissive decision. No promotion. Direct overlap occurred in training only. Evaluation products were absent from both fitting sources and bank within each fold. Repeated searches are dependent.
