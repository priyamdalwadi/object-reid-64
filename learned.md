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
