# Selective texture checks around the decision threshold

Two reviewers cleared this development experiment. [Confidence-based cascades](https://proceedings.neurips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf) motivate deferring uncertain cases to another scorer. Compare the [supplement](supplement.md) padded and multiscale secondary decisions from one multiscale record (160 DINO signs, four texture bytes, eight disagreement bytes, 128 SigLIP signs and 16 appearance bytes). The padded scorer ignores the texture bytes. Reproduce the controls and their calibration thresholds, fixed per fold. Original primary ranking, pair cutoff and unique winner required throughout.

Measure route fractions across all searches and raw-eligible unique leaders. Route only eligible searches. Use each scorer's own threshold. Compare never and always using texture, requiring both (check all initial accepts), switching if the absolute difference between initial confidence and cutoff is <=0.5, 1.5 or 3 logit units, and two one-sided rules checking only initial accepts or only initial rejects within 1.5. Include exact ties at the cutoff as accepts. Check monotonicity and report paired changes versus padded by fold, category, angle and scope. Simulate routing from both outputs without claiming measured cost savings. High-confidence mistakes may remain. Same >=85% correct accepted at measured +/-90 degrees and <1% each unfamiliar accepts and pair passes at 64 bytes. No fresh test.

## Findings

[Code](selective.py), [paired outcomes and route counts by fold, category and start](selective.csv). Both controls reproduced exactly from one record. Every arm retained 66828 correct first ranks and 61116 eligible correct. No accepted wrong known IDs. False pairs stayed at 413/66704 first and 17732/3447136 rolling. Of 159784 rolling searches, 69263 had an eligible unique winner. Routing was simulated, with both outputs computed.

|Rule|Routed|First hits /1408|First unfamiliar /856 and /832|Rolling hits /68112|Rolling unfamiliar /46632 and /45040|Hits gained / lost|False accepts prevented / added|
|---|---:|---:|---:|---:|---:|---:|---:|
|Pad|0|1034|16, 4|48763|583, 371|0 / 0|0 / 0|
|Always|69263|1023|13, 0|47217|400, 283|953 / 2499|304 / 33|
|Both|49717|993|13, 0|46264|389, 261|0 / 2499|304 / 0|
|0.5|6849|1035|15, 4|48254|476, 354|814 / 1323|157 / 33|
|1.5|20882|1026|13, 1|47335|402, 319|953 / 2381|266 / 33|
|3|40436|1023|13, 0|47217|400, 283|953 / 2499|304 / 33|
|Veto|12296|996|13, 1|46382|391, 297|0 / 2381|266 / 0|
|Rescue|8586|1064|16, 4|49716|594, 393|953 / 0|0 / 33|

The 1.5 window checked 13.1% of searches and 30.1% of eligible winners. It recovered every hit added by always using texture and prevented 266 of the 304 removable false accepts. It still lost 1428 net hits. All rules failed the first-gallery unfamiliar limit in fold 0.

The union of the two accepted-correct sets is 48763 + 953 = 49716. Any selector restricted to these two frozen decisions must miss at least 18396 genuine searches. Of those, 6996 failed ranking or the raw gate and 11400 had eligible genuine winners rejected by both confidence rules. The intersection of unfamiliar accepts is 650, including 13 in the first galleries of fold 0 where at most eight are allowed. Even a label-aware switch cannot meet the targets. This bound does not apply to retrained scores, changed thresholds or additional evidence. These are dependent development decisions. No independent test.
