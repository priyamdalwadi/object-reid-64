# Version 2 working results

This update tests limits of [the published preprint](https://doi.org/10.5281/zenodo.25695961). It does not replace the archived record. See the [pre-run plan](PLAN.md), [identity lock](ids.json), and [follow-up design](CONTROL.md).

## 1. Recognition transferred more reliably than rejection

The frozen orthogonal hybrid used the original 0.44465957847848475 cutoff with 64 bytes of appearance per identity. Two new ALOI panels exclude all 300 identities assigned previously. Matching used four views and a query 90° past the last view. The RGB caches had 28,800 distinct decoded frame hashes over the 400 prior and new RGB identities. Different physical objects or capture conditions cannot be inferred from hashes alone.

| Fresh panel | Correct known at gap | Worst unfamiliar acceptance | Correct on selected pairs | Direct wrong crossings | Worst direction |
|---|---:|---:|---:|---:|---:|
| A | 130,416 / 142,560 | 0.021% | 1,386 / 1,440 | 16 / 1,440 | 9 / 72 |
| B | 133,714 / 142,560 | 2.020% | 1,343 / 1,440 | 99 / 1,440 | 65 / 72 |

**Neither panel passed the complete protocol.** Ordinary recognition was 92.64% overall. All six 20-object groups cleared 85% mean recognition. Panel B exceeded 1% unfamiliar acceptance, including 1.389% at the primary gap in its worst split. Ordinary maxima use 12 probes and five splits per group. Each split and angle has 9,504 genuine and 47,520 absent decisions. Counts reuse images and gallery partners.

The [first](pairs0.csv) and [second](pairs1.csv) screens each used ten disjoint CLIP-selected pairs. A wrong record could pass the threshold even when the correct one won. Of 115 such crossings in 2,880 trials (3.99%), 99 came from ALOI 709 and 711. That pair still returned the right ID in 135/144 trials. Removing trials that reused the screening image left 108 crossings in 2,680 trials (4.03%). See [panel A](ordinary0-pairs.csv), [panel B](ordinary1-pairs.csv) and [group outcomes](fresh.json).

The [coordinate check](framing.csv) adjusted the query top-row signal by up to eight pixels while keeping crops and enrollment unchanged. Recognition stayed above 90% in both panels with both cues. Removing the position penalty and using the previously calibrated saturation-only rule gave 82.92% and 81.25%. Real changes to camera pose, lighting and segmentation still need testing.

## 2. Gallery size increases rejection risk

The [nested galleries](gallery.csv) use a separate schedule. Rotate each panel across 60 orders and enroll the first K objects. Positions 20 through 59 are always absent. Test all 72 starts only at the primary gap. Each panel contributes 172,800 absent decisions per size and 4,320 × K known decisions. These rates are pooled at one angle and differ from the ordinary worst-cell results.

| Panel | Size | Original recognition | Original FA | Adjusted recognition | Adjusted FA |
|---|---:|---:|---:|---:|---:|
| A | 2 | 91.48% | 0.206% | 91.48% | 0.206% |
| A | 12 | 91.48% | 1.272% | 89.77% | 0.475% |
| A | 20 | 91.48% | 2.105% | 89.75% | 0.760% |
| B | 2 | 93.80% | 0.193% | 93.80% | 0.193% |
| B | 12 | 93.78% | 1.793% | 91.90% | 1.439% |
| B | 20 | 93.74% | 3.033% | 91.84% | 2.427% |

**Retrospective improvement.** After seeing the failures, we tightened the original calibration rate to 0.005 × 2/K using only the original 40 calibration IDs. The cutoff rose to 0.465314 for 12 and 0.465665 for 20. The rule passed the two headline gates in A but failed rejection in B. The [calibration pairs](calibration_pairs.csv) yielded a lower cutoff (0.438809) than the original. Taking the stricter of the two added nothing. The [four control rows per size](controls.csv) include these duplicates. Pair columns apply each threshold to two-way trials with 1,440 directed decisions per panel, 72 per direction, 1,340 after screening exclusion. The new rule needs an unseen follow-up.

## 3. Five seeds change the comparison

The following means use the original 60 RGB validation objects, separate from the new panels. Each row uses identical trials and seeds 2026 through 2030. The first column uses cutoffs fitted to the original 40 calibration IDs. The last two columns use the evaluation scores themselves to compare recognition under common worst-cell false-acceptance caps. **Only the first column estimates performance of the independently calibrated rule.**

| Method | Calibrated recognition | Seeds with max FA ≥1% | R at <0.5% cap | R at <1% cap |
|---|---:|---:|---:|---:|
| Hamming | 62.01% | 0/5 | 88.59% | 91.58% |
| Weighted signs | 60.87% | 0/5 | 88.63% | 91.66% |
| Product quantization | 25.53% | 0/5 | 81.75% | 87.12% |
| Hybrid PQ | 94.77% | 0/5 | 94.76% | 95.85% |
| Hybrid independent | 96.24% | 2/5 | 94.67% | 96.30% |
| Hybrid orthogonal | 96.21% | 1/5 | 95.00% | 96.43% |

For the orthogonal hybrid, calibrated recognition ranged from 95.51% to 96.73%. Its worst seed reached 1.284% unfamiliar acceptance. The calibrated recognition difference from hybrid independent was −0.03 percentage points (paired 95% interval −0.27 to +0.17). The original single-seed ranking has little support. At the descriptive 0.5% cap the difference from full-budget weighted signs was +6.37 points (3.97 to 9.10). The comparison changes auxiliary cues and reference scoring as well as the code.

[Operating points](operating.csv) give fractions and direct counts. Labels test_001, test_005 and test_010 mean 0.1%, 0.5% and 1% caps. Threshold ties and reuse mean achieved rates can differ. [Intervals](intervals.csv) use 5,000 paired bootstrap draws, resampling 20 query identities per group or ten entire pairs with both directions. Seeds are averaged before resampling. Intervals condition on these galleries, partners, fitted thresholds and seeds. A zero-width interval for unobserved errors cannot certify a zero error rate.

## 4. Clean code replay

An isolated export of public revision 0e69ffb regenerated the COIL and ALOI features from raw archives on the original Windows host. The original pair list and model files were inputs. The replay regenerated 720 gray control rows, 1,800 matched rows, 1,440 directed pair rows and 18 summaries. [All 3,978 rows matched](replay.json), including numeric cutoffs. This checks the released code with the original environment. It is not a clean dependency installation or an independent replication.

The runtime reported OpenCV 4.12.0. The host had opencv-python 4.9.0.80 and opencv-python-headless 4.12.0.88 installed together, sharing a Python namespace. The original requirements specify opencv-python below 4.12. Do not copy that mixed installation. A fresh-environment run with a single compatible OpenCV distribution remains necessary. See [replay instructions](REPLAY.md) and the input hashes and package versions in replay.json.

## 5. Desktop measurements

| Stage | Median ms | p95 ms |
|---|---:|---:|
| RTX 2080 Ti, both encoders | 18.688 | 22.511 |
| Single-thread CPU, 2 records | 0.301 | 0.407 |
| Single-thread CPU, 12 records | 0.376 | 0.480 |
| Single-thread CPU, 20 records | 0.493 | 0.612 |

Each stage had 20 warmups and 200 calls. [Encoder measurements](gpu.json) use single masked RGB crops from 60 v1 identities with resident models, two views for SigLIP, device transfers, resizing and synchronization. Peak PyTorch allocation was 505,371,648 bytes including a 467,042,304-byte resident baseline. Minimum embedding cosine to cached outputs exceeded 0.99999 for both encoders. This excludes preprocessing from the raw camera frame.

[CPU measurements](cpu.json) include decoding each gallery and both reference scans. Query projection, final decision and shared bank setup are excluded. The decoded banks occupied 4,202,496 bytes. At 20 objects the gallery uses 1,280 bytes and the traced temporary peak for one call was 136,819 bytes, excluding other process memory. Sampled decisions matched the original implementation in 360 checks per size. [Synthetic mode](synthetic.json) was exercised on the same host to check the portable script.

These are separate timings. No Jetson latency, input power, energy or full camera throughput has been measured. A priority for the next evaluation is to freeze the size correction, then test different capture sessions and deliberately similar objects on a new camera. The 120 IDs are no longer unseen for further changes.
