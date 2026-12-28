# Amazon Berkeley Objects replay

Two agents reviewed the chair and sneaker protocols before scoring. This is a frozen exploratory comparison of original, brightness guard, signed shape, local detail and both cues. No fitting or retuning on these data. Each method stores one 64-byte record per listing. Excludes shared models, reference banks, transient queries and research logs.

* Primary chair test uses 22 spins, 0 degrees to 90 and 270 degrees (44 quarter turns). Secondary uses 0/20/50/70 to 160 degrees (90 from nearest enrollment).
* Sneakers use 60 catalog listings. Test photo 0 to 1 through 4 and separately 0 through 3 to 4. Unknown angles, potentially different crops, details, pairs or variants. IDs denote listings or spins, not verified physical instances.
* Single-view adaptation repeats the one input in the four packing slots. One valid cue suffices here. Four distinct views require three valid cues. Use white centered fit at 192 by 144, full frame for base, white reference for cues. Unavailable cues retain compact scoring. Report coverage.
* Require unique highest score at least 0.44465957847848475, then apply the existing winner veto (cue distance above 0.25 or brightness guard). No reassignment. Count correct accepted identities over all probes. Remove the true ID and repeat for unknown false accepts. Separately count all wrong records passing singleton verification over all wrong pairs. Target at least 85% recognition and below 1% false matches. Correlated probes limit generalization.

[Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), data copyright Amazon.com, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dataset and benchmarks by Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Jasmine Collins and Jitendra Malik. Manifest selects black office chair spins and black sneaker or trainer listings by title. No images redistributed.

## Frozen results

Each group uses a separate gallery. Recognition includes rejections as misses. Unknown acceptance tests a gallery missing the correct ID. Pairwise false matches measure wrong individual records passing verification. Cue coverage counts all comparisons with usable evidence on both sides. The remaining comparisons fell back to compact scoring for the last three methods.

| Dataset | Enrollment photos | Method | Correct | Unknown accepted | False pairs | Cue coverage |
|---|---:|---|---:|---:|---:|---:|
| chairs | 1 | original | 93.2% | 100.0% | 100.0% | - |
| chairs | 1 | guard | 93.2% | 100.0% | 100.0% | - |
| chairs | 1 | shape | 59.1% | 65.9% | 60.9% | 57.9% |
| chairs | 1 | detail | 52.3% | 59.1% | 57.3% | 57.9% |
| chairs | 1 | both | 54.5% | 56.8% | 55.4% | 57.9% |
| chairs | 4 | original | 100.0% | 100.0% | 100.0% | - |
| chairs | 4 | guard | 95.5% | 100.0% | 100.0% | - |
| chairs | 4 | shape | 63.6% | 59.1% | 61.5% | 55.8% |
| chairs | 4 | detail | 86.4% | 81.8% | 73.4% | 55.8% |
| chairs | 4 | both | 77.3% | 72.7% | 68.4% | 55.8% |
| sneakers | 1 | original | 59.6% | 92.1% | 68.4% | - |
| sneakers | 1 | guard | 60.8% | 92.1% | 68.4% | - |
| sneakers | 1 | shape | 52.9% | 84.2% | 56.5% | 47.8% |
| sneakers | 1 | detail | 41.7% | 60.8% | 42.0% | 47.8% |
| sneakers | 1 | both | 44.6% | 66.2% | 45.2% | 47.8% |
| sneakers | 4 | original | 35.0% | 98.3% | 75.5% | - |
| sneakers | 4 | guard | 35.0% | 98.3% | 75.1% | - |
| sneakers | 4 | shape | 33.3% | 95.0% | 71.7% | 27.2% |
| sneakers | 4 | detail | 25.0% | 76.7% | 59.2% | 27.2% |
| sneakers | 4 | both | 26.7% | 88.3% | 64.4% | 27.2% |

No method met both targets. In the primary test, original and guard recognized 41 of 44 known chair photos, yet every wrong chair pair cleared the fixed threshold. The combined cues reduced unknown accepts to 25 of 44 while recognizing just 24 of 44. Four-view original got 22 of 22 correct and also accepted all 22 unknown probes. Both strong ranking and poor rejection can coexist. These results apply to the fixed webcam threshold on catalog photos. They do not establish what a separately calibrated threshold could achieve.

Sneaker photo 4 is the only probe for four-view enrollment, so its recognition rate cannot be compared directly with the pooled single-view rate. Some listings may represent visually identical variants. The small number of independent products limits estimates of rare errors.

See [counts](abo-results.csv) and [replay code](abo_replay.py). Download manifest URLs to their file paths under a common root. In the CameraLab environment with the existing models and reference banks, run python abo_replay.py ROOT. The program verifies hashes, checks record size and writes local scores and aggregate counts.
