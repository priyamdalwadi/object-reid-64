# Learning rejection on same-category examples after query correction

[Quality-dependent calibration](https://www.sciencedirect.com/science/article/pii/S0167639315000643) motivates testing if crop proportions change the meaning of scores. Both agents reviewed and expect interactions to risk category bias. Freeze [cyclic](probe_gallery.md) original query shifts for calibration and evaluation. Compare confidence against standardized logistic fits with corrected primary top, corrected confidence and raw lead, with or without log width/height and its interactions with each of the three. Train on 252 original products alone, opposite development half alone, or both equally (mixed interaction primary). Only verifier labels change source. Both sources always train the underlying query shifts.

For fitting examples only, leave out each product across all views from both ridge normal equations, retain feature preprocessing and weights, fit intercept and subtract common target mean to align predictions. Verify a deletion per source against direct refitting. Group shared original families together. This is partial cross-fitting because galleries, underlying metric, banks, normalization and other products' targets still have indirect exposure. No evaluation or calibration product participates in fitting.

Train on all cyclic winners, positive if correctly ranked known, weight 252 total, equal per ID within source, equal known and absent mass per query. Fixed L2 logistic C=1 with intercept. Recalibrate both gates on original calibration, audit parity of raw scores, ranking, operating points, paired changes, first and rolling counts. Same 64 bytes, both +/-90 directions, >=85% accepted correct, both errors <1%, reused 387 products only.

## Results

Run cross_gate.py. [Decisions](cross-gate.csv), [gates](cross-gate-audit.csv), [paired effects](cross-gate-paired.csv), [coefficients](cross-gate-fit.csv). Group deletion agreed with direct solves and the control reproduced. All raw scores and ranks stayed identical. First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136.

|Verifier|First correct / unfamiliar|Rolling hits|Unfamiliar by fold|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|58224|877 + 750|6666|46|55455|
|Original 3|1190 / 18|56928|870 + 580|6666|68|55056|
|Original 7|1168 / 13|55537|737 + 499|5192|14|55178|
|Opposite 3|1190 / 16|56849|802 + 587|5192|89|55184|
|Opposite 7|1203 / 18|57387|864 + 591|5192|89|55027|
|Mixed 3|1188 / 17|56711|797 + 588|5192|87|55209|
|Mixed 7|1201 / 18|57403|880 + 605|5192|89|55124|

The primary mixed 7 rule gained 445 hits but lost 1266. It prevented 335 unfamiliar accepts while adding 193. Thin crops contributed 25 net saves. Unfamiliar accepts at starts 0,45,90,135 changed from 302,550,434,341 to 297,537,348,303. The first fold worsened by three while the second improved by 145. Raw thresholds moved from -.590 and .156 to .184 and .168. The aspect coefficient changed from -.030 to .372 between folds, with different interaction terms too. Including the aspect terms recovered 692 hits over mixed 3 at the cost of 100 extra unfamiliar accepts. No verifier reached the targets and none improved the retrospective two-cutoff ceiling under fold budgets. These repeated development searches provide no independent confirmation.
