# Shoe appearance comparison, locked before replay

Two agents reviewed this exploratory comparison before scoring. Use the previously inspected 20-frame shoe session with no exclusions. Verify hashes. Four enrollment poses per identity, three lighting conditions, estimated rotations. Recompute original and brightness guard and verify against archived full-frame decisions. Include compact with no veto. Share the exact full-frame base features across all methods so changing segmentation cannot explain gains. No detector retries. No task angle or test identity enters feature extraction or scoring.

The last four experimental bytes replace the guard brightness ranges at offsets 56 through 59. Keep the shared bounds at 60 through 63. Compare four signed silhouette offsets, four signed local dark-detail differences and both together (four bits each instead of eight). Aim to distinguish mirrored shape and stripe or lace patterns. Expect brightness alone to fail. Shadows, exposure, laces and the camera perspective can dominate.

Use the largest central foreground contour from absolute gray change against the same lighting block background after subtracting median border shift. Threshold at max(30, Otsu), close gaps with a 9-pixel ellipse, fill external contour. Require 2 to 60 percent area, centroid within 35 percent of the short image dimension from center, PCA length/width ratio at least 1.5. Resolve PCA sign by the brighter outer third (gray mean gap at least 5). No reflections or best-match flips. Use four equal longitudinal bands. Shape is the midpoint of the band lateral 5th and 95th percentiles relative to the PCA axis divided by 10 percent of total width. Detail uses the two sides of this midpoint, measuring mean positive darkness relative to the band's 90th percentile, divided by that percentile. Scale signed side difference by 1/0.15. Clip both to [-1,1]. Average at least three valid enrollment views, reserve code zero for unavailable. Missing cues retain the compact decision with coverage reported separately.

Use fixed original cutoff and winner. Veto only when mean absolute distance on the [0,1] cue scale exceeds 0.25. Never reassign. Report mug hits, left hits and right false matches separately. Compare all variants regardless of result. No threshold tuning. A single previously seen pair provides development evidence only. Raw images, per-frame logs and descriptors stay local.

## Replay results

Plan frozen in f0ac256. All 20 images passed the loader checks. Replaying the original and brightness guard reproduced all 18 archived decisions with zero raw score drift. Each method retained exactly 64 bytes per identity, checked at enrollment. This excludes shared models, working memory, lighting-specific empty backgrounds and the research archive.

| Method | Mug correct | Left shoe correct | Unenrolled right shoe accepted as left |
|---|---:|---:|---:|
| Original | 3/3 | 3/3 | 3/3 |
| Brightness guard | 3/3 | 3/3 | 3/3 |
| Compact control | 3/3 | 3/3 | 3/3 |
| Shape | 3/3 | 2/3 | 3/3 |
| Local detail | 3/3 | 1/3 | 0/3 |
| Shape and local detail | 3/3 | 3/3 | 1/3 |

All four left enrollment views and all six shoe probes passed the cue checks. All seven mug views failed the aspect ratio check, so the three new variants used the compact fallback for the mug. These results concern the full-frame replay, including floor pixels. The earlier detector enrollment failure remains unresolved.

| Mean absolute distance range | Left shoe | Right shoe |
|---|---:|---:|
| Shape | 0.061-0.262 | 0.077-0.206 |
| Local detail | 0.219-0.405 | 0.414-0.448 |
| Both | 0.182-0.248 | 0.237-0.319 |

The combined method missed the impostor under changed room light. Its distance ranges overlap. The detail-only ranges have a narrow gap on these images, but the frozen cutoff rejected two genuine views. Keep the cutoff unchanged here. Test whether this ordering survives across independent pairs with a separate calibration set.

One pair seen under three lights cannot establish a population error rate. Only the left shoe was enrolled. A right-shoe rejection means unknown. The physical angles were estimated, with enrollment through about 70 degrees and probes around 160 degrees. This does not validate a measured 90-degree rotation.

Run `python shoe_cues.py SESSION_FOLDER` in the camera environment after `full_frame.py` with the existing model assets. Local outputs are `shoe-cues.csv` and `shoe-quality.csv`.
