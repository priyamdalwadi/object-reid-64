# Matching the training search size

[Open-set biometrics](https://www.cvlab.cse.msu.edu/pdfs/Su_Kim_Liu_Jain_Liu_OpenSet.pdf) motivates treating gallery search as distinct from simple pair scoring. Two reviewers approved. Follow [probe_split](probe_split.md) midpoint ridge .1, original roles and gates. Compare the full-panel midpoint control with 22-record cyclic midpoint targets (primary). Average genuine score and confidence with signed true lead across known shifts, average the winning wrong score and confidence over absent shifts, then take their midpoint per query.

Compare adding standardized mean and population SD of primary and secondary scores among 21 entries after excluding the primary winner, with or without both maxima over the same 21. Confidence only, no change to raw comparison scores. Use per-search inputs with the same per-query midpoint target, half the query weight on known and half on absent shifts. Preserve total and source weights. Use the current 22 records alone at inference. Verify rank and raw parity before joint cutoff refitting. Reviewers warn runner scores can duplicate the gap. Report calibrated and hindsight outcomes separately. Same 64 bytes, +/-90, >=85% and <1% both errors. Repeated development galleries only.

## Findings

Run probe_gallery.py. Control counts reproduced. All context arms used the same raw score function as cyclic before calibration. Joint cutoff refitting can change raw pass counts. [Counts](probe-gallery.csv), [cutoffs](probe-gallery-audit.csv), [context coefficients](probe-gallery-fit.csv).

|Training|First correct /1408|First unknown /1688|Rolling correct /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Full panel|1185|22|56709|780 + 562|7018|14|55770|
|Cyclic|1208|19|58224|877 + 750|6666|46|55455|
|Add moments|1193|23|56930|819 + 775|3718|83|55494|
|Add maxima|1190|23|56895|817 + 773|3718|83|55426|

The primary cyclic change added 1515 hits but 285 unfamiliar accepts compared with the full-panel midpoint. Against the earlier genuine-only .1 run, it gained 299 hits and removed 1011 unfamiliar accepts and 285 wrong known decisions. Both first and rolling pooled recognition passed, but neither unfamiliar rate did. Pillows accounted for 946 of 1627 unfamiliar accepts, with only 14598/21296 correct. Even evaluation-label optimization requires at least 862 and 556 unfamiliar accepts for 85% recognition separately in these folds, above 466 and 450 allowed. No promotion. All results are dependent development searches.
