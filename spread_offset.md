# Predicting how far a match should stand out

[Quality and verification performance](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=150605) motivate measuring error by query difficulty. The [current verifier](lead_quality.md) has much higher correct acceptance on stools than pillows, yet stools also have frequent false accepts. Estimate the expected separation for each incoming query without category input.

Use the original cyclic training scores only. Average raw and confidence for true mates over present galleries (signed primary lead), subtract mean winning raw and confidence across absent galleries. Fit the same training-centered ridge .1 as probe_gallery, two targets, equal query weights within each source with mass 126 each. Freeze rank_gap and margin_gap. Subtract .125, .25 or .5 times predicted deviation from final confidence after verification (primary rank .25) or from both raw and confidence using respective outputs. Recalibrate unchanged four-start joint procedure. No other query, label or extra bytes used at inference.

Both reviewers approved and warn of false accepts on difficult views. Check zero controls, rank and gap parity, score scales, impostor tails and paired errors by predicted difficulty. Keep 387 development spins, +/-90, first and rolling 22-entry galleries, 64 bytes, >=85% correct accepted and both errors <1%. No fresh validation.

## Results

[Counts](spread-offset.csv), [threshold audit](spread-offset-audit.csv), [paired changes](spread-offset-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|margin_gap_2000|1218 / 13|58529|1183|3872|84|58367|
|margin_conf0.125|1245 / 23|59827|1625|11220|52|58758|
|margin_conf0.25|1225 / 18|58776|1290|4202|78|58961|
|margin_conf0.5|1207 / 15|58014|939|2486|97|58519|
|margin_both0.125|1246 / 23|59849|1642|11110|72|58790|
|margin_both0.25|1238 / 19|60026|1421|5742|98|58770|
|margin_both0.5|1216 / 24|59454|2294|8646|182|55313|
|rank_gap_2000|1215 / 13|58175|1045|4642|62|58362|
|rank_conf0.125|1221 / 18|58452|1273|8888|72|58692|
|rank_conf0.25|1226 / 17|58837|1161|4202|86|59067|
|rank_conf0.5|1208 / 15|58088|950|2596|91|58856|
|rank_both0.125|1232 / 19|59115|1254|9438|65|58957|
|rank_both0.25|1238 / 17|59913|1310|3740|132|58856|
|rank_both0.5|1222 / 22|59516|2235|7744|160|55345|

Run spread_offset.py from CameraLab. Both controls reproduced. The primary rank_conf0.25 adds 775 hits and 155 false accepts on predicted difficult probes, loses 113 hits and avoids 39 false accepts elsewhere. Mean within-panel standard deviations over fold/category/start cells were 2.75 for predicted confidence deviation and 8.39 for baseline confidence. Mean unshifted 99th percentile unfamiliar confidence was 10.56 in difficult cells vs 9.00 elsewhere.

Exploratory margin_conf0.5 gives 58014 hits but 939 unfamiliar accepts, 23 over budget. Fold 0 has 28624/34320 and 479/46632 while fold 1 has 29390/33792 and 460/45040. Both exceed the unfamiliar limit. Stool searches still produce 272 false accepts. No rolling pass. No evaluation cutoffs deployed.
