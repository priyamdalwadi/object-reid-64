# Learning features and compression under a 64-byte limit

## Research review before scoring

Three agents reviewed the literature, data and protocol. Can the representation rank the right object before compression? How much ranking survives encoding? Do known objects pass a threshold that rejects unknowns?

| Prior work | Mechanism and decision |
|---|---|
| [ITQ, Gong et al.](https://slazebni.cs.illinois.edu/publications/ITQ.pdf) | Rotate principal components to reduce binary sign error. Compare with random signs using Hamming and continuous-query diagnostics. |
| [PQ, Jegou et al.](https://doi.org/10.1109/TPAMI.2010.57) | Learn centroids for each block. A full query measures distance to a compact code. |
| [OPQ, Ge et al.](https://openaccess.thecvf.com/content_cvpr_2013/papers/Ge_Optimized_Product_Quantization_2013_CVPR_paper.pdf) | Rotate jointly with PQ to reduce reconstruction error. This objective does not directly optimize identity or unknown rejection. |
| [Deep product quantization](https://openaccess.thecvf.com/content_CVPR_2019/papers/Klein_End-To-End_Supervised_Product_Quantization_for_Image_Search_and_Retrieval_CVPR_2019_paper.pdf) and [DVHN](https://arxiv.org/abs/2112.04937) | Jointly train features and codes. More training identities and a new validation split would help control overfitting. No replication claimed. |
| [DINOv2](https://arxiv.org/abs/2304.07193) and [SALAD](https://arxiv.org/abs/2311.15937) | Evaluate stronger general features and use patch information. Mean patch pooling is a simple control, not SALAD or part alignment. |
| [Discriminative whitening](https://arxiv.org/abs/1711.02512) and [XQDA](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Liao_Person_Re-Identification_by_2015_CVPR_paper.html) | Downweight variation between views of the same identity. Test a regularized within-identity whitening variant. |
| [PVEN](https://arxiv.org/abs/2004.05021) | Compare mutually visible vehicle regions. Needs an independent parser and packed visibility metadata. Annotated test masks would give an unfair advantage. |

## Locked comparison

Reuse single-image [ABO](abo.md) enrollment with [grouped raw calibration](calibration.md), all 44 chair quarter turns and 240 unverified-angle sneaker queries. Use the [NiVe1303 mixed protocol](vehicle-benchmark.md), 300 known and 300 absent test identities. No test-selected cutoff. These are previously explored development datasets.

Fit transforms only on independent images. For ABO use [COIL-100](https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php), 12 evenly spaced views per object starting at zero. For NiVe use the remaining 103 train identities outside calibration and evaluation. Select 12 photos per ID in SHA256 path order, ensuring a second prefix if necessary. Verify splits, duplicates and numerical rank. Few independent identities, correlated frames, COIL domain mismatch, poorly estimated rotations and background cues are risks.

Evaluate DINO/SigLIP, DINOv2 Small and vehicle-only OSNet. DINOv2 uses native input aspect-fit to a 224 white square, equal separately normalized class and mean patch blocks, plus class-only float diagnostic. Earlier models retain existing pipelines. Compare each feature pipeline before and after subtracting fit mean and applying inverse square root of equally ID-weighted within-ID difference second moments. All unordered pairs, different prefixes only on NiVe, 50 percent shrinkage toward trace mean times identity, minimum eigenvalue 1e-8. Normalize final descriptors. Compare whole pipelines when preprocessing differs.

Preserve original mixed 64-byte record. Compare full cosine (diagnostic), Gaussian signs, PCA-ITQ (20 orthogonal updates), PQ and OPQ. Binary variants use 512 bits, Hamming and separate continuous projection vs signs cosine. PQ uses 128 blocks of 16 centroids with packed 4-bit indices, training mean centering, 12 Lloyd steps and deterministic initial samples, retaining empty centers. OPQ starts from PQ, alternates five full rotations and warm-started refits. Score both by negative squared distance to decoded centroids. Seed 2026. Count shared float32 transforms separately. Offline extraction scratch excluded. Report correct accepted, wrong known, rank, ties, unknown and singleton false matches. No universal 90-degree claim or edge performance claim.

## Main results

See [104 settings](learned-results.csv) and [training cutoffs](learned-gates.csv). Each cell below gives first-choice hits / correctly accepted / unknown accepted, all as counts. This table holds the feature pipeline fixed by domain. DINO/SigLIP plus plain random projection omits the original color and reference scoring.

| Method | Chairs, 44 | Sneakers, 240 | Night vehicles, 300 |
|---|---:|---:|---:|
| Original DINO/SigLIP system | 41 / 24 / 1 | 144 / 51 / 2 | 12 / 0 / 4 |
| Feature pipeline for rows below | DINO/SigLIP | DINO/SigLIP | OSNet |
| Float reference | 40 / 15 / 1 | 171 / 49 / 6 | 60 / 0 / 0 |
| Random signs | 37 / 12 / 1 | 141 / 34 / 6 | 61 / 0 / 0 |
| ITQ | 36 / 11 / 1 | 142 / 48 / 5 | 57 / 0 / 0 |
| PQ | 35 / 9 / 1 | 158 / 4 / 3 | 62 / 0 / 0 |
| OPQ | 34 / 9 / 2 | 153 / 12 / 5 | 62 / 0 / 0 |
| Whitened float | 41 / 18 / 1 | 188 / 56 / 5 | 81 / 1 / 0 |
| Whitened random signs | 37 / 15 / 1 | 162 / 26 / 6 | 62 / 0 / 0 |
| Whitened ITQ | 37 / 6 / 1 | 147 / 48 / 5 | 72 / 1 / 0 |
| Whitened PQ | 38 / 11 / 3 | 160 / 31 / 6 | 72 / 0 / 0 |
| Whitened OPQ | 39 / 15 / 4 | 171 / 63 / 6 | 74 / 0 / 0 |

No setting met the targets. On vehicles, replacing the generic extractor with OSNet raised float rank hits from 14 to 60. On the same OSNet inputs, adapting the features raised that to 81. The best whitened OPQ rank count reached 74 but no genuine probe passed its cutoff. The original still had more accepted hits on chairs. On sneakers the increase from 51 to 63 accepted also raised unknown accepts from two to six. The DINOv2 global plus mean patch float control ranked 40, 118 and 5 correctly. Architecture and preprocessing differ across extractors.

The OSNet centered matrices have estimated numerical rank 505 and 509 (plain and whitened) under the float32 tolerance. Its ITQ runs use 512 output bits including near-null PCA axes before rotation. Do not interpret those as 512 independently learned directions. Every other estimated rank exceeded 512. Fit and target file hashes were disjoint. Shared bytes exclude encoder weights, runtime scratch, ID mapping and offline caches. Binary continuous query scores use the same 64 bytes as Hamming. Float rows are diagnostics. The two ABO domains reuse objects across folds as gallery distractors. NiVe unknowns are absent identities. The shoe data are catalog listings. No test proves edge latency or power savings.

## Follow-up plan frozen before the second experiment

Two reviewers approved a separate NiVe test motivated by [camera bias research in person ReID](https://proceedings.iclr.cc/paper_files/paper/2025/hash/cea5ebedc384c5f4b4ef6b6eb29c197f-Abstract-Conference.html). For each training ID, subtract its equal-prefix average from each prefix's mean unit OSNet embedding. Average residuals per prefix over the reserved 103 IDs, one vote per contributing ID. Subtract the corresponding vector from the embedding and normalize at enrollment and query. Use zero correction for a new prefix. No prefix stored, no candidate removed. Compare with and without this metadata and with and without refitted whitening, float, Gaussian signs, continuous-query signs and PQ. Refit gates on the same calibration split. For known and unknown separately, compare the share of strongest nonmatches with the same prefix to their share among eligible nonmatches, splitting ties equally. This protocol requires different prefixes for true matches, so enrichment is diagnostic only.

## Camera results and engineering decision

[All 16 camera controls](learned-camera.csv). All eight uncorrected controls reproduced the primary rank, correct, unknown and pairwise error counts. With uncompressed OSNet, the query prefix accounted for 25.1% of candidates after excluding the mate but 39.7% of highest nonmatches on known probes. On absent identities the corresponding figures were 25.9% and 38.0%. This correlation could include viewpoint, traffic direction or illumination. Mean subtraction plus whitening raised float rank from 81 to 83 versus whitening alone. Both accepted one genuine match in 300. For whitened PQ, camera adjustment lowered rank from 72 to 70 while accepted hits went from zero to one. It needs 8,192 additional shared bytes for four prefixes. The result does not support deploying the correction.

The frozen primary OSNet pipeline achieved a median genuine cosine of 0.442 versus 0.559 for the median best match of an unfamiliar probe. Even without compression the two populations overlap enough to make reliable rejection difficult. Improve the feature extractor using identity-disjoint training with difficult cross-view pairs and similar-looking negatives. Evaluate a part-aware model against full-precision OSNet on fresh identities first. Freeze the extractor before choosing a compact encoding. The small set of 103 fitting identities, the cross-prefix assignment and the nighttime domain limit generalization. No significance or novelty claim.

## Reproduction

From CameraLab with [ABO manifests](abo.md), [NiVe and OSNet](vehicle-benchmark.md), DINO and SigLIP assets, the sibling rewind-lab COIL-100 archive and [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) config and safetensors in models/dinov2-small, run these scripts from this repository in order. Supply script paths relative to CameraLab.

1. `learned_features.py learned_cache` builds local research caches. All five cache sets had zero exact duplicate files. The model and archive checks are in the script.
2. `learned_eval.py learned_cache coil` and `learned_eval.py learned_cache vehiclefit` fit on separate banks. Concatenate the two results files and the two gate files separately, retaining one header each, to reproduce the tables.
3. `learned_camera.py learned_cache` runs the separate camera diagnostic and verifies the unchanged controls.

The comparison uses the actual packed byte arrays for matching. Feature caches allow deterministic comparisons during research and are not additional enrolled records. Storage for OSNet plus whitening and OPQ includes 2,134,016 shared transform bytes, in addition to the neural model and 64 bytes per identity. ITQ with OSNet plus whitening uses 2,101,248 shared transform bytes. No method used test identities to train codecs. As in the earlier ABO protocol, test probes are evaluated against full galleries including calibration distractors.
