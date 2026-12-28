# Direction count versus magnitude

Development only. Before scoring, feature and protocol reviewers approved all 12 configurations. Both expect extra precision might help at equal dimension but cost more through lost directions. This is a scalar quantization ablation motivated by [Lloyd](https://web.stanford.edu/class/ee398a/handouts/papers/Lloyd%20-%20Least%20Squares%20Q%20in%20PCM.pdf) and [multi-bit retrieval](https://github.com/VectorDB-NTU/Extended-RaBitQ), without a claim to their optimality or guarantees.

For each seed 2026 through 2029, regenerate the original Gaussian streams at full shape. Compare original 160/96 signs, nested 80/48 signs padded with zeros, and those same 80/48 signs with one additional magnitude bit each. Set signs on nonnegative values and high magnitude at or above the nonzero branch RMS of the pooled enrollment projections. All-zero vectors use positive low codes. Discard RMS. Decode to unit length using absolute levels 0.5 and 1.5 or constant for signs. Score continuous normalized query prefixes. Check serialization and 2026 reproduction.

Freeze the [two-way](two_way.md) pipeline at limit 24 and beta 0.5, refitting for each arm on all three ALOI development splits. Keep 64 bytes including padding, with 48 active bytes for short signs. Report first and rolling results, paired changes across all seeds, both false rates, no seed selection. Primary comparison is two-bit against full signs. Neither repeated galleries nor seeds represent independent objects. Leave reserve untouched.

## Outcome

[Runner](magnitude.py) and [all 96 panel and aggregate rows](magnitude.csv). Run from CameraLab after the two-way study. Control reproduced every audited first and rolling panel count for 2026. The high bit was set for 31.1 to 32.8 percent of evaluation coordinates across panel, branch and seed combinations. No per-record scale. Each mean below equally weights the four seeds over the same 18480 known, 99120 unfamiliar and 2568720 nonmatching pair trials per seed.

| Encoding | Correct accepted | Unfamiliar accepted | False pairs | Correct first rank |
|---|---:|---:|---:|---:|
| Full signs |76.96%|0.844%|0.409%|97.69%|
| Short signs |74.90%|0.794%|0.428%|97.42%|
| Two bits |75.04%|0.725%|0.405%|97.57%|

| Seed | Full hits | Short hits | Two-bit hits | Two minus full | Two minus short | Unfamiliar accepts full / short / two |
|---|---:|---:|---:|---:|---:|---:|
|2026|14375|13777|13828|-547|51|802 / 549 / 602|
|2027|14102|14138|13557|-545|-581|816 / 860 / 551|
|2028|14494|13655|14076|-418|421|1030 / 1062 / 1016|
|2029|13915|13796|14009|94|213|700 / 678 / 704|

Two-bit precision gained 0.14 percentage points over short signs but lost 1.92 points versus full signs at the locked calibration recipe. Some of this reflects more conservative rejection. All three 2028 arms failed the unfamiliar limit of 991 accepts. Across seeds, wrong accepted known-object matches totaled 4, 30 and 34 respectively. All arms missed 113 first-gallery hits and 15708 rolling hits. Keep the original representation. The high first-rank rate leaves a large gap between finding the best candidate and safely accepting it.
