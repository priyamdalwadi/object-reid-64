# Does a retrieval-specific encoder help at a quarter turn?

Two agents reviewed before inference. [An et al., UNICOM](https://arxiv.org/abs/2304.05884) train image retrieval features using clustered image-text data. Use the frozen [Qdrant ONNX port](https://huggingface.co/Qdrant/Unicom-ViT-B-32/tree/39a2ce1f140402e4221e878ff10f7e6ffe81a320) model.onnx as CameraLab/models/unicom-b32.onnx, SHA256 15ed6fdb6c3e027e0c838ec02498615e16b3d0933748671da98c184664b0f05b. No model files or photos in Git. Pretraining overlap with public catalog images is unknown.

Use all 6024 [patch statistics](patch_stats.md) source views plus the 192 separate reference views, checking hashes. RGB 448 object canvas, PIL bicubic 224, scale by 1/255 then apply pinned config means and standard deviations. The model sends input directly to patch convolution. Check NCHW float input and 512-element output, normalize to unit length, compare singleton and batch results, report local CPU cost. Product retrieval may help textured surfaces. Large patches and semantic grouping could hide small distinguishing details.

Repeat [assisted full](kiss_metric.md) unchanged then replace DINO or SigLIP with UNICOM, or concatenate unit DINO and unit UNICOM scaled by 1/sqrt(2) in the DINO branch. Refit means on original training and metric per branch with the same 48 separate training references. Generalize ridge denominator to twice feature width, metric trace to feature width. Same Gaussian seed 2026, 256 and 128 signs, 16 Lab bytes. Width changes alter random projections. Verify unchanged bytes, exact control counts and 64 bytes. Same smooth training, 823 raw calibration cap, confidence above all absent calibration winners. Both directions, original and extra starts, first and rolling. Report [hindsight diagnostics](mask_energy.md) separately. Target >=85% accepted correct at +/-90 degrees with <1% unfamiliar accepts and raw pair errors. Development only.

## Results

All 6216 input hashes verified. First-image singleton versus batch cosine was 1.0000001 in float32. All outputs normalized successfully. Extraction took 140.08 seconds using ONNX Runtime 1.23.2 CPU with six intra-op threads, batch size 16, four image workers, including decoding and hash checks but excluding session setup. Model file 467015701 bytes. These are local desktop measurements. No Jetson timing. Original control counts and thresholds reproduced. Unchanged branch and Lab bytes matched exactly.

|Variant|Original correct /11088|Extra correct /68112|Extra rank first|Extra absent /251432|Extra pairs /6961856|Diagnostic hits|
|---|---:|---:|---:|---:|---:|---:|
|DINO and SigLIP|9291|39032|66046|1600|33286|42408|
|Replace DINO|9035|37831|66545|1441|31966|42254|
|Replace SigLIP|8828|37395|65998|1423|23606|41999|
|DINO plus UNICOM and SigLIP|9537|39423|66529|1616|31262|42334|

Fusion reached 86.01% original with 2/10080 unfamiliar and 1518/454608 raw false pairs. On extra it gained 391 hits but increased unfamiliar accepts by 16. First extra galleries declined from 475 to 469 of 704, with 19 versus 17 of 2392 unfamiliar accepts. Replacing DINO gave the most correct rankings but lost 1201 correct accepts versus control. All arms had zero wrong known accepts. Under hindsight pair and unfamiliar budgets no variant beat the extra control. No promotion. These are correlated development trials.

Run [unicom_extract.py](unicom_extract.py) then [unicom.py](unicom.py) from CameraLab after patch_stats and kiss_metric. The local cache holds features and source hashes. [Decisions](unicom.csv) and [retrospective diagnostic](unicom-budget.csv).
