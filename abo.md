# Amazon Berkeley Objects replay

Two agents reviewed the chair and sneaker protocols before scoring. This is a frozen exploratory comparison of original, brightness guard, signed shape, local detail and both cues. No fitting or retuning on these data. Each method stores one 64-byte record per listing. Excludes shared models, reference banks, transient queries and research logs.

* Primary chair test uses 22 spins, 0 degrees to 90 and 270 degrees (44 quarter turns). Secondary uses 0/20/50/70 to 160 degrees (90 from nearest enrollment).
* Sneakers use 60 catalog listings. Test photo 0 to 1 through 4 and separately 0 through 3 to 4. Unknown angles, potentially different crops, details, pairs or variants. IDs denote listings or spins, not verified physical instances.
* Single-view adaptation repeats the one input in the four packing slots. One valid cue suffices here. Four distinct views require three valid cues. Use white centered fit at 192 by 144, full frame for base, white reference for cues. Unavailable cues retain compact scoring. Report coverage.
* Require unique highest score at least 0.44465957847848475, then apply the existing winner veto (cue distance above 0.25 or brightness guard). No reassignment. Count correct accepted identities over all probes. Remove the true ID and repeat for unknown false accepts. Separately count all wrong records passing singleton verification over all wrong pairs. Target at least 85% recognition and below 1% false matches. Correlated probes limit generalization.

[Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), data copyright Amazon.com, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dataset and benchmarks by Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Jasmine Collins and Jitendra Malik. Manifest selects black office chair spins and black sneaker or trainer listings by title. No images redistributed.
