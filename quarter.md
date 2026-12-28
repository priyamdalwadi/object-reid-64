# Quarter-turn transfer, stage one

Three agents reviewed this diagnostic before scoring. Keep the earlier 22 black office chair gallery and 44 quarter-turn probes. Use the same grouped raw and joint calibration. Raw threshold applies to all wrong pairs individually. Unknown probes use leave-mate-out with retesting and no reassignment. Targets require 38 correct, at most 9/924 singleton errors and zero unknown accepts. Separately report the strongest global raw-only retrospective result obeying both constraints and the pooled per-fold gate bound from pairwise.py. Neither is deployable.

All six hard-negative heads from the prior experiment remain fixed. Check global and fused features for each seed and the frozen centered control. Compare float, asymmetric 512 random signs, 128 four-bit product quantizers and relative coordinates from 128 training landmarks. Each landmark is the normalized four-view mean for a different auxiliary training chair. Standardize anchor similarities on nonself training views, clip at three standard deviations and store 4 bits per coordinate. Use cosine for decoded landmark codes. Include float landmark control. All gallery scores derive from one stored record per object per method. No test-fitted transforms.

For the transfer variant learn a regularized linear residual from both side views to the same front embedding, using 128 prior training identities only. Subtract the training mean per role and normalize. Preserve identity in unsupported directions by adding the predicted residual to the query. Dual ridge penalty 1. Neither the side sign nor an angle label enters inference. Compare to the previously centered identity mapping. For both methods learn PQ on the train gallery, 16 centroids per block, 12 steps, deterministic initialization, negative squared distance. The small fit pool risks overfit. No converged codebook claim.

Motivated by [cross-view correlation](https://arxiv.org/abs/1607.02204), [view prediction](https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhou_Viewpoint-Aware_Attentive_Multi-View_CVPR_2018_paper.pdf), [relative representations](https://arxiv.org/abs/2209.15430) and [product quantization](https://doi.org/10.1109/TPAMI.2010.57). A transfer hypothesis, no priority claim.

Keep a separate unseen chair-family pool for subsequent validation. Exclude the 22 old chairs and all 144 previously considered training candidates. Group transitively on available catalog identifiers, model numbers, model names and photo IDs. Require model numbers. Reserve at least 300 unfamiliar objects and a separate 22-object gallery. Do not score this pool in stage one. Existing sneakers and vehicles lack ground-truth quarter turns and remain transfer checks.

## Stage one results

[All scores](quarter-results.csv). Across 64-byte methods the highest retrospective bound under both error constraints was 37/44. An uncompressed transferred descriptor reached 40/44 only with hindsight. This rules out threshold-only success for these fixed compact scores under the defined gates on these chairs. No tuning on the independent pool.

## Reviewed stage two

Earlier turntable photos within an object have the same pixel dimensions. The matcher must not exploit them. Use a foreground mask from the individual image, delete white background, crop per view to detected support, aspect-preserving square fit on white. Ignore dimensions, EXIF, identifiers, angle, and other views. On failure use the full frame and report. No metadata-based features. The standardized crop does not eliminate all photographic correlations.

On 128 auxiliary chairs train balanced L2 logistic regression, C=1, using fixed raw similarities and absolute appearance differences between a front and a side. Evaluate only on old 22 development chairs at this stage. Inspired by [DINOv2 object recognition](https://arxiv.org/abs/2307.11067), [view-tolerant pooling](https://arxiv.org/abs/1406.4216) and [PCB](https://arxiv.org/abs/1711.09349). Compare DINOv2 Base at 224 and 448 with SigLIP at 224. Use centered full cosine diagnostics, 512 neural bits (320+192) or 384 bits (256+128) plus 16 bytes, Gaussian projection seed 2026 per encoder, continuous query. Compare the same 384 signs without the supplemental profile (zero padding). Profile variants pack either median gray and mean absolute horizontal gradient in eight equal height bands or mean Lab plus edge response in four bands. Mask erosion, reserved missing code, mean differences, maximum differences and coverage. Include a profile-only diagnostic. No score tuning on the 22. Continue reporting nominal and retrospective results separately.

## Independent pool reservation

Determine first complete family representative by SHA256 ID and screen 256-bit difference hashes within distance four of old or prior families. Assign first 88 to calibration (four 22-chair panels), next 66 to known validation (three panels), next 300 to absent validation (100 per panel). Both +/-90 for known, one alternating sign per absent. Calibration uses the next gallery cyclically to simulate unknowns with one sign per ID. Freeze one primary method before calibration. For validation require at least 113/132 correct, at most two absent accepts and at most 93/9372 false pairs. Report results by gallery. Repeat probes share objects. This tests one 22-object gallery at a time. Same-class chairs may differ by style and color. Neither calibration nor validation images are to be scored during stage two.

## Standardized foreground results

[Development scores](foreground.csv). With DINOv2 Base at 224, 256 DINO bits, 128 SigLIP bits and 16 Lab and gradient bytes produced 44/44 unique rank hits, 30/44 accepted correct and 3/44 absent accepts at the cross-fitted raw gate. 448 pixels gave 29/44 accepted. No segmentation fallbacks occurred in 450 images. [Calibration](quarter-cal.csv), [known](quarter-known.csv) and [absent](quarter-absent.csv) manifests hold public image references only, credit Amazon.com and [ABO authors](abo.md). 21 families were screened out by dHash, leaving exactly 454. The reserve has not been scored.

## Stage three, before scoring

Two reviewers approved a test of how many bytes to give regional appearance, inspired by [GOG](https://openaccess.thecvf.com/content_cvpr_2016/papers/Matsukawa_Hierarchical_Gaussian_Descriptor_CVPR_2016_paper.pdf) and [SILTP](https://shengcailiao.github.io/doc/liao-cvpr10-bgsiltp.pdf). Keep the same 224 descriptors and neural sign prefixes. Reuse 48+16 as control. In eight foreground bands, 32+32 uses L median, mean a and b and gradient; 16+48 adds 20th and 80th percentiles; 0+64 adds local contrast fraction and high-frequency residual. Compare an additional 16+48 layout replacing the two percentiles with contrast fraction and residual. Ignore unsupported bands and report coverage. Use 160/96 and 80/48 bits for the two smaller neural blocks. Use absolute differences, log1p scaling, median, mean, upper quartile and pooled support. Compare class-balanced L2 logistic regression to reweighting each query's closest nonmate by mean neural similarity (lightness similarity for no neural signs), giving that negative half the negative weight. Use fixed C=1 and fit-only scaling.

On 128 auxiliary chairs use four consecutive identity folds. Fit on 96 and estimate unknown maxima for each of the 32 other IDs against its next 22 different IDs cyclically, each side probe once. Use the lowest cutoff giving below 1% unknown and raw pair errors on pooled cross-fitted scores. Refit on 128 and apply unchanged to development. Score scale may shift. Also report retrospective bounds. The reserved calibration and test panels remain untouched.

## Stage three results

[Profile comparisons](quarter-rich.csv). In development on visually similar black office chairs, the eight-band quantile profile accepted 43/44 known probes, but also 15/44 absent probes. The auxiliary training distribution produced a dangerously permissive threshold. The base layout uses the new log-space summaries here. Do not compare it as if identical to the stage two scorer.

## Stage four readiness screen, locked

Two agents reviewed this developmental screen. Keep the 454 reserved families untouched. Test the Stage 2 linear differences, Stage 3 log layouts (base, short and quantiles), and robust differences normalized by genuine variation on the same three layouts. Use plain and hard negative weighting on fit-only identities. Robust inputs use log1p of absolute differences divided by per-channel training genuine median (floor one code step), and mean, median and upper quartile pooling. Use both raw and raw plus competitive top-two gap as in [calibration](calibration.md), motivated by [open-set neighbor rejection](https://doi.org/10.1007/s10994-016-5610-8). Pair counts use the raw cutoff only.

Four consecutive 32-ID outer folds on the auxiliary 128. Fit each model on 96. In four 24-ID inner folds, fit on 72 and compare each of 24 held-out identities with 22 other objects cyclically (one alternating angle per absent ID), plus one matched known probe per ID with 21 other objects. Calibrate on the pooled inner predictions only. Evaluate outer gallery of first 22, both directions, plus remaining ten entirely absent, both directions. No overlapping training and held-out IDs. Changing fit sample sizes may shift the logit scale. Readiness requires 150/176 known correct, zero of 80 unknown accepted, at most 54 false pairs out of 5,456. Rank qualifying candidates by worst-fold hits then total hits, fewer errors and simpler method. This is a development check on 40 unfamiliar IDs, not a population estimate. Do not open the reserved validation panel based on rank alone.

## Readiness and primary method lock

[All development folds](quarter-nested.csv). Only log-base, class-balanced without extra mining and with joint gating qualified. It accepted 163/176 known (43, 44, 41 and 35 of 44), zero of 80 absent probes and 17/5456 wrong pairs. This is selection evidence. Three reviewers approved the following single-use prospective validation of that primary method.

- Fit once on all 128 training chair IDs with log-base, no hard weighting and 224-pixel standardized foreground DINOv2 Base plus SigLIP. Persist only shared means, seeded projections, scaler and logistic parameters. Compare a separately calibrated 512 neural-bit control (320 DINO and 192 SigLIP). No model or threshold changes after the locks.
- Primary record offsets 0-31 DINO signs, 32-47 SigLIP signs, 48-63 four bytes per height band (mean Lab and scaled horizontal gradient). Signs packed high bit first. Score from serialized records only. Query stays full precision. Rank by logistic score, require a unique winner exceeding or equaling both raw and gap cutoffs. Reject pairs with no common valid bands. Also report independent raw-gate nonmate FMR.
- Calibrate with calibration.fit joint using 88 designated chairs. Four galleries with both true directions and the next panel's alternating sign as unknown. Exactly 176 known and 88 unknown, 5632 nonmate comparisons. Require zero calibration unknown accepts and at most 56 nonmate passes. Freeze and publish numeric gates before validation. The calibration set does not validate the error rate.
- For three final 22-record galleries enroll one front per known object. Score each of 66 known chairs at +90 and -90. Use one predetermined alternating sign per 300 disjoint unknowns, 50 per direction per panel. Report each panel and pooled results. Include uncertainty and shared-gallery limitations. No post-test model switching. Direction, manifest ID and image dimensions are unavailable to the comparator.

## Final numeric gate lock

[Model digests and thresholds](quarter-lock.csv). Fit and calibration only. The initial float32 dot products showed a maximum logit difference of about 0.000011 on reversing gallery order. Before calibrating, switched both reference and byte decoder dot-product accumulation to float64. The integer records are unchanged. Reference features matched exactly on both earlier development and calibration; logit and reversal discrepancies were below 1e-12. Each 22-entry gallery is 1,408 bytes. The serial scorer reads the shared model, these bytes and query vectors only.

- Primary log-base accepted 172/176 calibration probes with 0/88 unknown accepts and 1/5632 wrong pairs. Fixed cutoff 4.254668616680733, gap zero, unique top required.
- Neural-only control accepted 99/176 with 0/88 unknown accepts and 1/5632 wrong pairs. Fixed cutoff 7.736790006797892, gap zero, unique top required.

Neither rate estimates independent performance. No validation scores were opened before this lock.

## Independent chair outcome

**Missed the unknown-accept target.** The primary model identified and accepted 126/132 (95.45%) at a true quarter turn. It passed 3/9372 (0.032%) wrong pairs. It accepted 3/300 unfamiliar chairs (1.00%). The strict target required two or fewer. [Panel counts](quarter-validation.csv).

| Gallery | Accepted correct | Both turns correct | Unknown accepted | False pairs |
|---|---:|---:|---:|---:|
| 1 | 41/44 | 19/22 | 2/100 | 2/3124 |
| 2 | 43/44 | 21/22 | 0/100 | 0/3124 |
| 3 | 42/44 | 20/22 | 1/100 | 1/3124 |
| Pooled | 126/132 | 60/66 | 3/300 | 3/9372 |

All 132 known queries ranked first, 65/66 positive-index and 61/66 reverse-index probes passed, six rejected, none assigned a different identity. Neural-only control accepted 69/132 and 1/300 absent. No segmentation fallbacks. A separate audit reproduced counts from serialized codes. The nominal exact one-sided 95% upper limit for unknown accepts is 2.56% assuming independent probes. Repeat angles and shared galleries limit inference. These are same-category catalog turntables, not identical models or real camera returns.

Each record is 64 bytes. The shared transform and fitted coefficients use 1,186,160 array bytes plus gates and two encoder networks. PC GPU only. Research caches, identifiers and index are outside the descriptor budget. When four bands are valid the two rounded quantile positions both resolve to the third ordered value, so those summaries are redundant.

## Reproduction

Credit [Amazon Berkeley Objects and authors](abo.md), CC BY 4.0. Download each manifest URL to its relative path under CameraLab/abo. Use the existing SigLIP model and [DINOv2 Base](https://huggingface.co/facebook/dinov2-base) under models/dinov2-base. Run from CameraLab in the [earlier environment](vehicle-benchmark.md). Stage one needs the [local descriptor study](local-study.md). Stage two onward use quarter_extract.py with fit dev cal known absent. The setup reads the three quarter panel manifests from abo. Run quarter_final.py calibrate, then pack, then validate as separate processes, then quarter_audit.py. Published SHA checks require byte-identical models. Keep separate reproduction hashes and thresholds on other builds.
