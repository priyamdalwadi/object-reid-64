# Independent product transfer for mix0.25

Freeze [margin_blend](margin_blend.md) commit 0168016. Fold 0 raw 3.505474031861064 confidence 10.627074298280752, fold 1 raw 3.428563634870346 confidence 11.49816710881931. One trained fold per panel. No new scores before manifest freeze. Both reviewers approved with family and exclusion checks.

Use [ABO](abo.md) family_pool transitive components, excluding every earlier local spin image and spin manifest including family-new and confidence-new. Keep its model-number requirement and single product type. Categories in priority order RUG, VASE, DRESSER, OTTOMAN, PHOTO_FRAME, MIRROR. The last two come only from HOME and HOME_FURNITURE_AND_DECOR. Tokenize first metadata listing's en_US titles by lowercase ASCII letter runs. Require photo and frame or frames for PHOTO_FRAME, mirror without photo for MIRROR. Assign alternating folds 0,1 after sorting all six names by SHA256 of blend-v1/ plus category, regardless of shortfalls.

Take up to 40 valid families per category in family_pool hash order, eight frames 0 through 315 every 45 degrees. Skip missing or undecodable sets, SHA overlap with prior files or earlier selected family. Keep repeated views within an object. Flag dHash <=4 against any prior file and report sensitivity excluding such probes only, fixed galleries. Never drop visually similar cases from primary. Report shortfalls, no substitutes, below 23 unevaluable. Use first 22 and all cyclic 22-entry galleries at starts 0/45/90/135. Opposing enrollment views, each +/-90 query separate, [catalog angles](azimuth.md). Require pooled >=85% correct accepted and both unfamiliar and raw pair rates <1% for first and rolling, 64 bytes. Report category and fold counts, distinct offenders. Shared poses and shifts are dependent. No retuning, physical identity or camera metrology claims.

## Before scoring

[Manifest](blend-manifest.csv) SHA256 c257b5a911fa2462eeb95d7c862114e728237e83aa95798ae16913205b13dfdc. All 185 selected products have eight views. Fold 0 has 40 rugs, 40 photo frames, 26 mirrors. Fold 1 has 28 vases, 27 dressers and 24 ottomans. No missing or SHA exclusions in selected prefixes. Near flags affect one ottoman, six frames and 20 mirrors. Both reviewers checked the scorer. The manifest parser reads the exact bytes checked by digest and verifies the repository copy. The previous counts come from the frozen repository CSV. Assert unique winners. Report sensitivity excluding flagged probes only with gallery membership unchanged. Prior data and credit in [ABO](abo.md).

## Independent result: failed

[Search counts](blend-transfer.csv). Run blend_pool.py then blend_transfer.py from CameraLab against the frozen manifest and prior caches. Both model reconstructions matched calibration thresholds exactly and reproduced the development counts. Two images used full-frame fallback. All 1480 images stayed in scope. Each trial stores 64 bytes from two views. The shared encoders and training bank are additional memory.

|Group|First hits|First unfamiliar|Rolling hits|Rolling unfamiliar|Rolling false pairs|Distinct false-accept sources|
|---|---:|---:|---:|---:|---:|---:|
|Mirror|36/176|0/32|983/4576|0/832|132/114400|0|
|Photo frame|16/176|6/144|814/7040|148/5760|1518/274560|11|
|Rug|128/176|0/144|5700/7040|70/5760|1166/274560|3|
|Dresser|95/176|3/40|2604/4752|103/1080|1298/123552|8|
|Ottoman|172/176|0/16|4100/4224|0/384|0/97152|0|
|Vase|174/176|0/48|4884/4928|0/1344|0/133056|0|
|Pooled|621/1056|9/424|19085/32560|321/15160|4114/1017280|22|

First raw passes 123/31504. Rolling fold 0 had 7497/18656 correct, 218/12352 unfamiliar and 2816/663520 false pairs. Fold 1 had 11588/13904, 103/2808 and 1298/353760. Categories and folds are confounded. The 175 accepted wrong known searches are separate from unfamiliar accepts. Rolling correct hits by signed turn were 9819 (+90) and 9266 (-90), each out of 16280.

Removing flagged probes only leaves 592/896 first hits, 7/368 unfamiliar and 116/26912 raw. Rolling sensitivity gives 18260/27808, 304/13640 and 3960/884048. Neither passes. Initial unfamiliar samples include only two distinct ottomans and six vases. Repeated searches do not prove population-level rates. The large gap from development warrants new cross-category development checks before spending further holdouts. These families are retired from model selection.
