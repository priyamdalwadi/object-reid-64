# Local evidence and hard negatives, uncompressed

## Research and decision before scoring

Three agents reviewed the literature and data before this comparison. Two reviewed the final training schedule. This experiment keeps every gallery representation in float32 and every candidate eligible. It evaluates representation quality before considering any new compression.

| Prior work | Idea used or tested |
|---|---|
| [DELG](https://arxiv.org/abs/2001.05027) and [Patch-NetVLAD](https://openaccess.thecvf.com/content/CVPR2021/papers/Hausler_Patch-NetVLAD_Multi-Scale_Fusion_of_Locally-Global_Descriptors_for_Place_Recognition_CVPR_2021_paper.pdf) | Combine global retrieval with local information. We compare every pair, avoiding the recall limit of a shortlist. |
| [Deep ViT descriptors](https://dino-vit-features.github.io/paper.pdf) and [DINOv2](https://arxiv.org/abs/2304.07193) | Mutual patch correspondence can survive position changes. Repeated textures and background can match by accident. |
| [PCB](https://arxiv.org/abs/1711.09349) and [PVEN](https://arxiv.org/abs/2004.05021) | Regional pooling preserves location. Fixed grids can misalign across views. PVEN also uses visible-part information. We do not use test annotations or claim a PVEN replication. |
| [Vehicle triplet embedding](https://arxiv.org/abs/1901.01015) and [batch-hard triplet training](https://arxiv.org/abs/1703.07737) | Rank another view of an identity above a confusable nonmatch. Train with related objects and compare against an equally trained random-negative control. |
| [Sampling Matters](https://openaccess.thecvf.com/content_ICCV_2017/papers/Wu_Sampling_Matters_in_ICCV_2017_paper.pdf), [FaceNet](https://arxiv.org/abs/1503.03832) and [retrieval fine-tuning](https://arxiv.org/abs/1711.02512) | Extremely hard negatives can be mislabeled and random negatives may be trivial. Sample among five closest distinct eligible negative IDs. |
| [Previous benchmark](learned.md) | Keep raw and within-ID whitened global controls. Features are frozen DINO/SigLIP for products and OSNet for vehicles. Learn a separate shared residual transformation. |

## Frozen protocol

Same single-view ABO and mixed NiVe splits and calibration gates as the [earlier uncompressed references](learned.md). Report unique first choices, accepted correct, wrong known and unknown accepts, ties and singleton false pairs. ABO unknowns are simulated by removing the mate. NiVe uses truly absent identities. No test tuning, no claim of independent validation or measured angles for shoes or vehicles.

- Training only. Reserve the same 103 NiVe fit IDs. For each ABO domain select the first 128 complete eligible listings in SHA256 ID order among 144 candidates. Require nonempty model numbers and exclude shared item IDs, model numbers and image IDs. Use non-office chairs at four equally spaced views and sneaker/trainer titles without the word black at five catalog indices. Exclude exact duplicates and training listings with near-identical perceptual hashes to evaluation or prior selected images (256-bit dHash, distance at most four). Apply available family metadata screening. Use fewer if necessary. Brands and visually similar styles may still overlap. Verify evaluation byte hashes and order against the previous caches. No label or view metadata at inference.
- Local features. DINOv2 Small final patch grid, same native image to white 224 square. Average to 4 by 4, subtract fit mean per cell, unit normalize cells and whole grid. Compare corresponding cells. Separately average to 8 by 8 and unit normalize cells. Take top eight mutual nearest cosine similarities, zero-fill missing slots, deterministic first ties. Compare this alone and fused 75/25 with global. No masking via test labels.
- Main ablation. Center global vectors on the domain fit mean and normalize. Evaluate global alone and concatenation with square-root weights for 75% global and 25% spatial cosine. Compare frozen, random-negative and hard-negative heads for each. The residual output is normalized x + U V x, inner width 64, V random, U initially zero, full-dimensional output. No binary or quantized features.
- Each of seeds 2026, 2027, 2028 uses 100 AdamW steps, learning rate 0.001, weight decay 0.01. All fit identities once per step. Sample two views of each identity with distinct camera prefixes, quarter-turn chair views or different shoe indices. Mine the closest example per other identity at the positive's camera prefix, angle or index. Random control samples uniformly among eligible IDs, hard samples from the five closest IDs. Same initialization and pairs. Mean softplus of (negative cosine minus positive cosine) divided inside the softplus by 0.1. Check training gaps, negative diversity and embedding spread. No seed selection.
- Primary comparison is the change in accepted correct and unknown counts with hard versus random negatives on fused vectors. Inspect ranking separately. Cross-domain heterogeneity, small identity counts, shoebox or detail images, weak localization, correlated views, repeated use of the test sets and severe nighttime domain shift limit generalization.

## Results before the camera follow-up

[All scores](local-scores.csv), [training diagnostics](local-fit-log.csv), [cutoffs](local-gates.csv), [independent product images by reference](local-training.csv). Two chair families, one sneaker family and one sneaker duplicate candidate were excluded before reaching 128 per domain. All 66 chair, 300 sneaker and 1,800 vehicle evaluation and calibration files matched the earlier hashes in order. Only training identities fit the heads. Credit for [Amazon Berkeley Objects](abo.md), [NiVe1303](vehicle-benchmark.md) and models as in those benchmarks.

| Fused inputs | Random negative IDs, correct | Hard negative IDs, correct | Hard rank hits | Unknown accepts, random to hard |
|---|---:|---:|---:|---:|
| Chairs, 44 | 21.0 | 28.3 | 43.0 | 1.33 to 1.33 |
| Sneakers, 240 | 40.0 | 47.3 | 181.3 | 6.33 to 7.33 |
| Vehicles, 300 | 0.67 | 0.0 | 77.3 | 0 to 0.33 |

Means across three matched runs. Both samplers take the nearest eligible photo for the chosen negative identity. Random chooses the identity uniformly and hard chooses among the five nearest IDs. Chair hard hits were 25, 31, 29 compared with 21, 22, 20. Shoe whitening alone achieved 63 accepted and six unknown accepts. Vehicle hard training on global descriptors alone reached 83.7 rank hits but no accepted hits. The 8 by 8 mutual match control alone accepted 4, 9 and 0 respectively.

## Follow-up locked before scoring

Two agents reviewed the separate nighttime diagnostic. [Single-camera training](https://ojs.aaai.org/index.php/AAAI/article/download/6985/6839) and [camera-aware proxies](https://arxiv.org/abs/2012.10674) motivate testing sampling by camera group. No target metadata enters scoring. Repeat positive-prefix mining, allow all prefixes, or alternate between anchor and positive prefix by step and identity for 50 percent each over 100 steps. One negative per anchor per step. All-prefix has more frames to choose from. Both random and hard ID sampling, same schedules, seeds and fit-only data. Compare centered and whitened global branches with and without unchanged local features, frozen references and all trained heads. Refit the same raw gate per method. Log selected same-prefix share and held-out errors. The prior failure motivated this experiment on previously seen data.

## Camera diagnostic results

[Scores, thresholds and score medians](local-camera-scores.csv) and [training diagnostics](local-camera-training.csv). Four frozen controls and 72 fitted runs. The positive-only control reproduced the earlier centered global and fused results. With hard mining, the share of negatives from the anchor group was 0%, 50% and 35.0% under positive-only, balanced and unrestricted sampling. For centered fusion the average first-choice counts were 77.3, 79.7 and 81.7 of 300. No genuine probe passed the threshold in those nine runs. Only one of 36 hard-training runs accepted any genuine match (one vehicle). No setting in the entire comparison met all targets. All methods use the prior raw calibration rule. These runs reuse vehicles and do not constitute independent trials.

## Interpretation

- Chairs showed the clearest gain from hard selection. With hard training, adding spatial features raised accepted counts from 24.7 to 28.3 of 44 while mean unknown accepts rose from 1 to 1.33. The best rank is not a measure of safe rejection.
- Sneakers performed better with simple in-domain global whitening than the trained fusion. A catalog index can show a detail, sole or multiple shoes. It is not a measured angle.
- Night vehicles remained hard even in full precision. Neither patch voting nor changing the camera mix fixed the overlap between genuine and nonmate scores. Fixed grids assume aligned parts and do not infer which sides are visible. A useful next comparison would be a trained vehicle part parser on new identities, with no test masks as input to matching.
- Three seeds describe optimization variability, not independent sampling. Record sizes for fused heads are 29,184 bytes for products and 26,624 for vehicles. The width-64 residual branch leaves the entire input in its skip path. These are uncompressed experiments. Record and head sizes in the CSV exclude the encoders, training caches and shared preprocessing arrays.

## Reproduction

Use the [earlier feature setup](learned.md) and run from CameraLab. Download each URL from [training manifest](local-training.csv) to its file path relative to the abo folder. The manifest is the fixed input. The optional local_selection.py records selection logic for the original ABO metadata snapshots, candidate downloads and duplicate screens. File order and SHA256 are verified during extraction.

1. Run local_extract.py to prepare the full-resolution embedding and local patch caches in local_cache. It pools 16 by 16 final tokens to 8 by 8 for mutual matching and subsequently to 4 by 4 for spatial matching.
2. Run local_eval.py for the primary comparison. The local output named local-training.csv contains diagnostics published here as local-fit-log.csv. It is separate from the repository's image manifest.
3. Run local_camera.py for the vehicle diagnostic and local_export.py to refit and verify product heads against the published metrics. Model matrices and means remain local in local_cache/heads. Reproduce an embedding by applying the stored centering, optional global whitening and square-root weighted fusion, followed by unit normalization of x + U(Vx).
4. Training is local PyTorch CUDA using the earlier feature environment. All comparisons use float32 descriptors, exhaustive search and a fixed fit schedule. Logs contain aggregate metrics only. Repeated evaluation can vary with hardware or library versions.
