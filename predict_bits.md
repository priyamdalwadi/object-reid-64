# Can a side view predict the enrolled signs?

[Asymmetric deep supervised hashing](https://arxiv.org/abs/1707.08325) learns different representations for database and query. Here database codes remain fixed. Both reviewers approved this development study. Using [cyclic](probe_gallery.md) splits, fit weighted centered ridge from unit DINO + SigLIP (primary) or UNICOM to the 320 signed neural bits, equal total mass 126 per source, paired side views, penalties .1 (primary) and 1. Use continuous predictions without intercept against stored signs, cosine zero at zero norm. Add 2 (primary) or 5 times cosine to confidence only. Reviewers expect smaller weights to reduce duplication of existing evidence.

Check training vs held-out alignment because opposite-half fitting IDs participate in their own reference bank. Verify rank, raw scores, records, control, first and rolling counts and paired changes. Report fixed control cutoffs alongside recalibration which may change both thresholds. No evaluation families in fitting. Same 64 bytes, >=85% accepted at +/-90, <1% each false-pair and unfamiliar accepts. No independent validation.

## Results

[Decisions](predict-bits.csv), [thresholds](predict-bits-audit.csv), [paired changes and frozen thresholds](predict-bits-paired.csv), [cosines](predict-bits-alignment.csv). The control reproduced. First denominators 1408 and 1688, rolling 68112 and 91672. Columns give correct / unfamiliar accepts.

|Encoder, penalty, weight|First|Rolling|Frozen rolling|Wrong known rolling|Hindsight hits|
|---|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|58224 / 1627|58224 / 1627|46|55455|
|Dual .1 2|1189 / 21|56878 / 1515|60378 / 2504|77|55420|
|Dual .1 5|1180 / 15|56337 / 1379|61245 / 3452|64|55536|
|Dual 1 2|1191 / 21|56921 / 1515|60351 / 2453|77|55429|
|Dual 1 5|1184 / 16|56550 / 1406|61241 / 3419|64|55478|
|UNICOM .1 2|1187 / 21|56811 / 1517|60216 / 2392|84|55450|
|UNICOM .1 5|1174 / 15|56134 / 1392|61021 / 3291|64|55149|
|UNICOM 1 2|1191 / 21|56929 / 1534|60282 / 2405|84|55407|
|UNICOM 1 5|1180 / 15|56351 / 1395|61104 / 3335|67|55197|

Raw comparisons were identical. Recalibration moved fold 0's raw cutoff from -.590 to 1.226 in every variant, reducing false pairs from 6666 to 3718 of 3447136 (first 132 to 84 of 66704). Primary training bank mean mate cosine .852 dropped to .655 on evaluation products against .579 for the strongest nonmate (equal fold means). Fitting on these bank IDs confounds bank membership with supervised fitting. The primary model gained 601 hits but lost 1947, and prevented 418 unfamiliar accepts while adding 306. No arm passed. Even hindsight selection of both cutoffs separately per fold fell short of 57896 hits under the fold error limits. Retain the control.
