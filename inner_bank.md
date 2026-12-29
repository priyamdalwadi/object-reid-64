# Training the correction on excluded galleries

[Stacked generalization](https://www.sciencedirect.com/science/article/pii/S0893608005800231) motivates stricter separation of training stages. Two reviewers approved. Inside the opposite development half, simultaneously set aside 24 products per category at cyclic positions starting floor(j*n/3) for j=0,1,2. Exclude all starts of each selected family. Confirm unique family coverage and at least nine remaining per category. Build 22-entry cyclic galleries in each 24-product block. Average repeated midpoint targets per query before applying original weight. Only two absent shifts per probe in a block can increase noise.

Compare original cyclic, same blocks in-sample, same blocks excluded from reference bank, and excluded from bank and metric (primary). Refit both smooth heads on original training with each changed encoder. Use original correction inputs throughout, training changes confined to the opposite-half labels. Log score drift. Retain original outer evaluation model, joint gate calibration, first and rolling and hindsight. Same 64 bytes, >=85% correct accepted at measured +/-90 and <1% each unfamiliar and raw. No independent test.

## Outcome

[Counts](inner-bank.csv), [thresholds](inner-bank-audit.csv), [training targets](inner-bank-fit.csv), [paired changes](inner-bank-paired.csv). All original decision rows reproduced. The exclusion arms used banks of 96 and 99 remaining products vs 192 and 195. Average target raw scores in the matched blocks fell from -.501/-.600 to -1.032/-1.187 under the nested fit. Mean confidence targets fell from 2.290/2.196 to 1.985/1.856.

|Treatment|First hits /1408|First unknown /1688|Rolling hits /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Original|1208|19|58224|877 + 750|6666|46|55455|
|Matched blocks|1185|24|56316|740 + 717|3938|74|55294|
|Bank excluded|1201|27|57582|1010 + 852|5632|73|55036|
|Nested|1227|34|58860|1017 + 1214|7304|124|55204|

The nested fit improved recognition by 2544 hits over the matched blocks but introduced 774 net unfamiliar accepts. It lost 90 feasible hits under retrospective gate selection. The training distribution changed substantially, including the amount of reference data. This test does not establish that direct overlap alone caused the changes. No promotion. Outer test families were excluded per fold, but these are repeated development searches.
