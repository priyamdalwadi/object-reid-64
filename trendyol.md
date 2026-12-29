# Product-trained DINOv2 with GeM at fixed storage

Both reviewers approved before inference. Credit Trendyol DinoV2 Image Similarity Model, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), [original](https://huggingface.co/Trendyol/trendyol-dino-v2-ecommerce-256d), [v2.1 used here](https://huggingface.co/Trendyol/trendyol-dino-v2.1-ecommerce-256d/tree/c315d0ae11f4896fe0962a767d685cfab29f79d4). Download model.safetensors as CameraLab/models/trendyol-v21.safetensors, SHA256 5ba54402e876cd9b0461f8d203771ae8b576123e9501f2165ff7b73ab69e81ce. No remote model code execution. No model weights or images distributed. Unknown public-catalog pretraining overlap.

Use local PyTorch inference following the pinned configuration and [DINOv2](https://github.com/facebookresearch/dinov2) ViT-B/14. Input the same 448 RGB object canvas resized bilinear to 224, ImageNet normalization. Final normalized patch tokens without CLS, GeM p=2.9, linear projection, inference batch norm, unit 256-vector. Check hashes, complete tensor coverage, norms, singleton agreement and local cost across 6984 development views plus 192 reference views.

Replace the original DINO vector throughout all eight [category exclusions](category_drop.md), including references, query correction and the bank. Refit dimension-dependent components, ridge scaled by twice actual width, seed 2026. Keep 184 first-branch signs and all non-DINO bytes. Verify old counts and non-DINO byte parity. Same grouped calibration, first and rolling 22-object galleries, two opposing enrollment views, +/-90 queries, 64 bytes, >=85% accepted and <1% both errors. Report [label-aware limits](excluded_odds.md) separately. Expect better product cues, possible difficulty with thin views and closely related variants. Different resizing and feature width confound attribution. No held-out inference.

## Preflight amendment before image inference

The preflight assertion stopped on the checkpoint pooling buffer. Both reviewers approved using its full-precision scalar (within 0.0001 of 2.8727). The config value 2.9 initializes the module before state loading. Reference loading replaces the registered buffer with model.pooling.p from the pinned tensor file. No other design changes.

## Results

Run trendyol_extract.py and trendyol.py after neighbor_cache.py from CameraLab. The 347132884-byte file passed its digest and key checks. Stored GeM exponent 2.8727121353149414. First singleton with explicit attention versus batch with scaled dot product attention had cosine 1.0. All 7176 input hashes and output norms passed. No direct comparison to the remote wrapper. Extraction took 88.76 seconds including decoding and hashing, excluding model load and cache write, with batch size 32, PyTorch 2.7.1+cu118 and NVIDIA GeForce RTX 2080 Ti. No edge-device latency estimate.

All eight archived baseline counts reproduced. The 41 bytes beyond the first 184 signs and the projected SigLIP query coordinates were identical. [Paired counts](trendyol.csv) and [label-aware limits](trendyol-bounds.csv) use w=0 for original, w=1 for product encoder. First denominators are 1408 known, 1688 unfamiliar and 66704 wrong pairs. Rolling denominators are 68112, 91672 and 3447136.

|Encoder|First correct / unfamiliar / pairs|Rolling rank 1|Correct accepted|Unfamiliar|False pairs|Known wrong|Hindsight local / relaxed|
|---|---:|---:|---:|---:|---:|---:|---:|
|Original|1175 / 48 / 181|66254|56141|2987|7876|145|52885 / 52885|
|Product|1161 / 53 / 188|66449|55052|3860|8646|180|51403 / 51431|

Reject replacement. It gained 1028 correct decisions but lost 2117, preventing 411 unfamiliar accepts and adding 1284. It ranked the true item first 195 more times, but only 55187 correct leaders passed raw verification. Even with evaluation labels and no pair constraint the two-threshold upper bound was 51431 hits under the 916 unfamiliar cap, short of 57896. First-gallery relaxed ceiling 1192 is below 1197 needed. The apparent advantage in ranking does not imply reliable open-set identification. Searches overlap and all evaluation products are reused development items. No independent access.
