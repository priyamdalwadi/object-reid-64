# Horizontal aspect augmentation on ALOI

Two reviewers approved this four-arm development experiment. Related [test-time augmentation for retrieval](https://arxiv.org/abs/2002.01642) and the [prior catalog study](square.md). A horizontal warp changes apparent proportions but cannot recover hidden detail. Only the original measured 90 and 270 images count as probes.

Repeat the physical [scaled log](spread.md) control with 64 active bytes. Resize the supplied-mask white composite in its tight bounding box to aspect multipliers 0.5, 1 and 2. Scale each to longest side 210, nearest-even rounding with minimum one, centered in 224 white, OpenCV bilinear interpolation. Empty masks remain white and invalid. Verify the unit multiplier against native input. Retain original mask eligibility, geometry, appearance and 96 patch signs.

Compare native or averaged global descriptors with and without learning both discriminant maps on the three individual variants. Averaging takes the unit vector from each pass then normalizes their equal mean per physical photo per network, in all roles. Estimate setup statistics from the corresponding native or averaged setup features. Without training augmentation use that same representation in map fitting. With training augmentation include the three distinct inputs as equally weighted views only for between and within covariance on fitting IDs. Each ID keeps equal mass. No extra held features for head training. Recompute mapped agreement, power scales, 5% negative head and first-gallery gates under the same cross-fitting. Report first and all galleries, number of large width changes recovered, error rates and pass cost. No reserve access.

## Results

Run [warp_extract.py](warp_extract.py) then [warp.py](warp.py) from CameraLab. [Counts and paired changes](warp.csv). The unit input reproduced every original crop. Baseline counts, eligibility, patch bits and non-neural terms matched. Each extra pass across 1680 photos took about 15.3 seconds on the PC RTX 2080 Ti, including resizing and both encoders after loading. Training-only augmentation needs no extra inference pass. Averaging needs three global passes per image.

| Mapping | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | Large change /2420 |
|---|---:|---:|---:|---:|---:|---:|
| Original |104|9|13653|881|4114|632|
| Training only |103|10|13983|1007|4334|725|
| Average |103|10|13792|989|4114|702|
| Both |104|9|13748|893|5060|663|

Training only gained 487 and lost 157 hits but exceeded the unfamiliar budget by 16. Its 93 net additional large-change hits comprised gains of 92 and 23 in panels zero and one and a loss of 22 in panel two. Averaging reached 74.63% with 0.998% unfamiliar accepts pooled, yet 468/33040 unfamiliar accepts in panel zero. No variant met the recognition target.

## Follow-up on hard positive cases

Both agents approved pairing training-only augmentation with the four previously defined [positive tail objectives](failure.md). Repeat training only with negative 5% loss. Compare 15% and 30% positive tails on rows and on identity means using equal positive weight per eligible identity in those four arms. Keep the original cross-fitted scorer inputs native, unique fit ID offsets by group, unchanged scales and gates. Verify parity and convergence. Track both-view hits, never-correct objects and the same width subgroup. Additional pressure on difficult positives might suppress easy matches. No new identities or reserve access.

### Positive tail results

Run [id_risk.py](id_risk.py) with --augmented after warp.py. [Counts](warp-risk.csv) and [fit diagnostics](warp-risk-fit.csv). Training-only control counts reproduced. All 15 fits converged with maximum absolute gradient below 5.7e-7. Enrollment remains 64 bytes and inference uses one native global pass per backbone.

| Training objective | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | Large change /2420 | Both /9240 | Never /420 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original augmented |103|10|13983|1007|4334|725|6403|68|
| Row 15% |103|12|13904|862|5016|668|6364|67|
| ID 15% |104|12|13878|854|4950|659|6333|67|
| Row 30% |104|11|13920|961|5016|719|6325|66|
| ID 30% |104|11|13920|954|5016|719|6325|66|

Both 30% arms reached 75.32% and ranked 18107 queries first. ID30 reduced unfamiliar accepts by 53 against the training-only control while losing 63 hits. Panel zero still passed 448/33040 unfamiliar probes (1.36%) and had 14 accepted wrong known decisions. The first galleries missed both recognition and unfamiliar targets. Relative to the unaugmented scaled log control, ID30 gained 267 hits at the cost of 73 additional unfamiliar accepts and 902 additional wrong pairs. This is a comparison on overlapping development shifts. No claim of independent validation.
