# Two independent eight-byte palettes

Both reviewers approved this ALOI development study. Following [Reznik on quantizing distributions](https://www.reznik.org/papers/CVPR10_ICMV_quantization.pdf) and [multi-view matching](polarity.md), preserve each opposing view separately. Reproduce the higher-similarity proxy control. Keep seed 2026 setup palettes, ID30 two-way scoring, raw allowance 24 and independent half-gap gate. Refit each arm. No reserve access.

Store two 8-byte strings across offsets 44 to 55 and 60 to 63. Compare direct square-root frequencies rounded to nearest even (16 bins at 4 bits or 32 at 2) with enumerated compositions (24 or 32 bins). For the latter scale square-root frequencies to sum to K, floor and distribute remaining units to the largest remainders, lower bin first on ties. Choose the highest K with C(K+n-1,n-1) below 2^64, respectively 53 and 36. Rank separator positions in colex order plus one, unsigned little-endian, zero for missing. Only 32 bins compare both encodings directly.

Normalize decoded counts to unit L2 per endpoint. Compare the higher log BC similarity or log BC against the mean of decoded probability distributions. Skip a zero endpoint in averaging, score zero with neither. Keep all validity masks. Verify byte round trips, swap symmetry, disappearance, distortion, decode time and both error budgets. A second endpoint can increase accidental matches. No extra per-object state.

## Findings

[Runner](twins.py), [codec](twin_codec.py), [paired counts](twins.csv), [distortion and cost](twins-coverage.csv). Run from CameraLab after the polarity study. The proxy reproduced. No valid endpoint disappeared among 834 views per codec. Byte checks and reversal tests passed. In the matched 32-bin comparison, panel mean squared Hellinger distortion dropped from 0.0434 to 0.0633 with direct codes to a range of 0.00325 to 0.00602 with enumeration. Decoding both endpoints took about 14 to 17 microseconds per record with enumeration versus 0.5 to 1.2 for direct in single PC batches, excluding extraction, normalization and scoring. No edge timing claim.

| Code | Rule | First hits /132 | First unknown /708 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 |
|---|---|---:|---:|---:|---:|---:|
| Proxy 24 | Max |109|7|15307|939|11506|
| Direct 16 | Max |109|6|15028|650|10472|
| Direct 16 | Mean |107|7|14726|687|9328|
| Direct 32 | Max |107|6|14602|722|10934|
| Direct 32 | Mean |108|6|14971|768|11022|
| Enumerated 24 | Max |109|7|15140|768|11264|
| Enumerated 24 | Mean |109|7|15272|956|11220|
| Enumerated 32 | Max |112|10|15330|944|9746|
| Enumerated 32 | Mean |112|8|15445|907|9592|

The 32-bin enumerated mean gained 408 and lost 270 hits relative to the proxy. It reduced unfamiliar accepts by 32 overall but had 387, 94 and 426 of 33040 across panels. Two exceeded 1%. Net gains of 344, -68 and -138 show dependence on the first group. The corresponding max rule was the only arm accepting wrong known identities (15). The mean still missed one first hit, exceeded the first unknown allowance by one, and needed 263 more rolling hits. The mean result motivates a direct 128-bit encoding of pooled probabilities. This is development evidence only.
