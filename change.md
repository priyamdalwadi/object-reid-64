# Which changes accompany missed quarter turns?

Two agents reviewed this descriptive [viewpoint](https://visionbook.mit.edu/object_recognition_v3.html) audit. Use the frozen [failure analysis](failure.md) and its original 420 ALOI development IDs. No refitting, new recognition trials, reserve access or exclusions from recognition results.

Classify fully usable IDs as never, mixed or always accepted correctly over 44 exposures. Separate partly and wholly unavailable IDs, retaining their outcome counts. For fully usable IDs measure absolute 0 versus 180 difference and the mean absolute deviation of the two sides from the enrollment mean. Also report absolute difference between those two deviations. Use natural log mask width and area, 1st to 99th percentile height as fraction of frame, four band fill fractions, and outer native lightness, color (chroma, a, b) and texture (Laplacian, gradient) codes. Average absolute differences over coordinates. For DINOv2 and SigLIP use one minus cosine, normalizing the pooled enrollment. Measure average maximum cosine to other eligible enrollment centroids across the 22 galleries containing each object, excluding self.

One observation per ID. Report median, quartiles and counts by panel and pooled. Compute descriptive AUC (ties half) for never versus always, higher discrepancy or higher rival agreement predicting never, undefined if either absent. Mixed cases remain in summaries. Only front/back and rival comparisons are enrollment diagnostics. Side-dependent measurements cannot be used at enrollment. These are associations on selected extremes, not generalization evidence.

## Observations

[Run change.py](change.py) after the failure audit. [Outcome counts](change-outcomes.csv) and [feature distributions](change-summary.csv). The 420 identities comprise 66 fully usable never, 75 mixed, 273 always, three partly unavailable and three entirely unusable. The 66 never group had 2256 raw rejections, 418 confidence rejections and 230 rank failures. The always group supplied 768 of the 881 unfamiliar accepts when absent from galleries. Easy recognition does not imply reliable rejection.

| Change to side | Never median | Mixed | Always | AUC |
|---|---:|---:|---:|---:|
| Absolute log width |0.668|0.442|0.058|0.881|
| Absolute log area |0.600|0.354|0.066|0.889|
| Height fraction |0.068|0.038|0.010|0.876|
| Lightness |28.875|14.25|7.5|0.906|
| Texture |19.188|12.875|6.0|0.904|
| DINOv2 cosine distance |0.535|0.346|0.141|0.976|
| SigLIP cosine distance |0.188|0.140|0.063|0.961|

Front/back area disagreement had AUC 0.518. Nearest rival enrollment similarity had AUC 0.476 for DINOv2 and 0.450 for SigLIP. The side-view associations partly reflect inputs already used in recognition.

## Follow-up on conditioning comparisons on silhouette change

Both agents approved this development test, motivated by [viewpoint-aware re-identification](https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhou_Viewpoint-Aware_Attentive_Multi-View_Inference_for_Vehicle_Re-Identification_CVPR_2018_paper.pdf). Reproduce scaled log. Compare reducing the four fill bytes to four nearest-even 4-bit fractions in two bytes, with the remaining two zeroed. Quantize from original byte values divided by 17. Add area alone or width and area, each with and without interactions. Use number of foreground columns and foreground pixels. Floor counts at one and average natural logs of opposing views. Encode as one plus nearest-even rounding of 254 times mean log divided by log of maximum (192 or 27648). Zero marks inactive or invalid. Compare decoded logs with the absolute difference to continuous query log counts. No changes to invalid handling.

Append active differences after original scaled log transformation. Interaction arms also multiply each of the 12 standardized original scores by the mean standardized active differences. Estimate all scales using balanced training comparisons only. Refit identical 5% loss heads and gates. Keep all slots, 64 bytes, original angles and cross-fitting. Report both errors and large width changes (absolute log change at least log 2) for diagnostics only. Changes can reflect camera distance and segmentation as well as rotation.

### Extent results

[Runner](extent.py) and [all counts](extent.csv). Control parity, byte round trips and equality of unaffected features passed. No log codes exceeded the representable range. The large-change subset contains 110 fully usable probe directions, repeated 22 times each. All 198 invalid known trials remain in the full denominators.

| Features | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | Large change hits /2420 |
|---|---:|---:|---:|---:|---:|---:|
| Original |104|9|13653|881|4114|632|
| Packed |104|9|13667|875|4136|646|
| Area |103|10|13585|935|4202|593|
| Width and area |105|13|13836|1040|4180|728|
| Area interactions |102|12|13447|1081|3916|458|
| Both interactions |103|11|13641|1068|3850|657|

The packed control uses 62 active bytes with two zero bytes. Its small gain came with 407/33040 unfamiliar accepts in panel zero. Adding both measurements increased hits by 169 versus packed, but unfamiliar accepts exceeded the pooled budget by 49. Panel zero rose to 534/33040. On large width changes, adding both measurements gained 74 hits in panel zero and 23 in panel one but lost 15 in panel two relative to packed. No arm met all requirements.

At baseline, 632/2420 large width changes succeeded versus 13021/15862 other usable opportunities. Even recovering all 1788 large-change misses while retaining every other outcome would yield 15441 hits, still 267 short. This arithmetic describes the observed split, not an achievable operating point.
