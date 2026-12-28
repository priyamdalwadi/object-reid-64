# A small network trained on actual quarter turns

Both agents reviewed all arms. Inspired by [contrastive multiview coding](https://arxiv.org/abs/1906.05849). Reproduce the four-view [5% loss model](tail_risk.md), then replace only the 96 local signs by either a four-view or 72-view CNN. Keep 64 bytes, original eligibility, 0/180 enrollment and single 90 or 270 query. The extra training angles never enter the setup, scoring, calibration or evaluation inputs.

Use the original four groups of 32 held identities. Each CNN trains only on the other 96. Train the final CNN on the 128 fitting identities. Cache extra images only for the union of fitting IDs. Use supplied masks, black background, full-frame RGB and mask resized by area to 64 square. Exclude training frames with fewer than eight eroded mask pixels. On each of 400 updates draw 48 different training identities uniformly. Draw an eligible starting view uniformly for each identity, then pair with +90 modulo 360. The symmetric loss also compares the reverse direction. Use four cardinal views or 72 views at five-degree intervals. No augmentation. Reset seed 2026. Use 3x3 stride-two bias-free convolution, batch norm and SiLU at widths 16,32,64,96, concatenate spatial means and population SD then project to 96. Symmetric cross entropy on unit-vector dot products divided by 0.1. AdamW at 0.001, weight decay 0.01. Final step only.

Freeze running statistics for inference. Recompute setup role means on the 12 references for each model. Use unit network outputs, center and normalize as for patch features. Keep existing nuisance and discriminant transforms on global branches, cross-fitted 5% loss training and first-gallery gates. Report bit balance, ties, coverage, both error rates, shared size and time. Small training sets can encourage memorization. Downsampling can lose subtle details and full-frame cues may exploit the rig. Repeated angles add no independent identities. Development only.

## Results on 420 development identities

Run [cnn_frames.py](cnn_frames.py), [cnn_train.py](cnn_train.py) and [turn_cnn.py](turn_cnn.py) from CameraLab after the earlier studies. Local caches contain images and embeddings. Only [training diagnostics](cnn-training.csv), [bit statistics](cnn-bits.csv) and [evaluation counts](cnn-results.csv) are shared. The control counts reproduced and every non-CNN comparison channel and validity mask matched exactly. All 198 unavailable known trials remained in the denominator.

| Local block | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | Rank /18480 | Wrong known accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| DINOv2 patches |104|9|13581|825|4092|17980|19|
| CNN four views |104|8|13609|893|3784|17957|19|
| CNN 72 views |104|11|13478|867|4180|17976|0|

Four-view training gained 28 accepted hits over the patch control but added 68 unfamiliar accepts. In panel zero it accepted 469/33040 unfamiliar probes. The 72-view CNN lost 131 hits versus four-view training, with no wrong known acceptances but 867 unfamiliar acceptances. No arm met the original-gallery requirements of 113 correct and at most seven unfamiliar accepts. The data do not justify claiming a benefit from denser training angles.

Each CNN adds 393120 shared bytes including running statistics, replacing the patch projection and keeping the global encoders. In the three rolling panels the CNN sign blocks had 50.1% to 53.1% positive bits, no constant columns and no duplicate valid blocks within panels. There were no eligible top ties. Training loops for 30 models totaled 79.69 seconds on the PC RTX 2080 Ti. The final models took 9.4 to 17.0 ms per batch collection of 1168 preloaded frames, excluding image preparation, global inference and matching. This is neither an edge-device measurement nor live latency. No independent reserve access.
