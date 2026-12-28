# Sharing DINO bits between local and global features

Two reviewers approved a physical development study and suggested the split-global controls. Inspired by [DELG](https://arxiv.org/abs/2001.05027), test score fusion with a fixed storage allocation. Freeze [two separate 32-bin palettes](twins.md) scored by their mean, 2026 Gaussian streams, ID30, two-way offsets, pair allowance 24 and half gap. No reserve access.

Reproduce full DINO CLS. Split its first 160 signs into 128+32 or 96+64. Preserve original prefix and global opposing-view reliability. Compare five suffixes per split. Zero padding omits the suffix score (60 or 56 active bytes). Split-global keeps the original signs. Three local options use [block 6 mean, block 12 mean or block 12 SD](layers.md) instead. Fit each local map separately on the same training-only folds, native and warped, using the same role setup and 64-axis discriminant procedure. Use the corresponding Gaussian suffix columns. Normalize continuous probes within each segment, divide sign dot by square root of segment width. Only the prefix receives the original DINO compensation. Use an extra uncorrected suffix term except for padding. Regenerate all supports and gates.

Check fixed bytes, matched control, paired changes, large aspect and recurring errors, extra shared costs and fallback. Small blocks can be noisy. An extra fitted score can change decisions even with identical original signs.

## Development results

[Runner](dual.py), [scoring](dual_score.py), [paired counts](dual.csv). Run from CameraLab after layers. Original counts and unaffected fields matched. No usable image needed the CLS fallback. Each local arm adds a shared dense 768 by 768 float32 discriminant map (2359296 bytes), setup statistics and a score coefficient. The setup bank additionally holds 24 projected float32 suffixes (3072 or 6144 bytes). Gaussian columns are reused. Training caches are temporary. No additional neural pass is required for these DINO summaries. No hardware speed claim.

| Suffix | Bits | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Recurring | Large change hits /2420 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original |0|112|8|15445|907|9592|603|1276|
| Padding |32|113|8|15589|976|11022|599|1355|
| Padding |64|112|9|15376|932|10604|583|1280|
| Global |32|111|5|15174|823|7722|611|1158|
| Global |64|113|7|15435|866|8976|622|1236|
| Block 6 mean |32|109|5|15395|714|12188|462|1248|
| Block 6 mean |64|111|5|15304|703|12276|477|1266|
| Block 12 mean |32|110|6|15163|686|9240|445|1208|
| Block 12 mean |64|110|8|15354|859|8822|560|1225|
| Block 12 SD |32|110|6|15321|818|10274|498|1271|
| Block 12 SD |64|112|6|15362|860|9504|439|1285|

Removing 32 global signs gained 144 net hits but allowed 69 additional unfamiliar accepts. With just 60 active bytes it came within 119 hits of 85% overall. First galleries had one too many unfamiliar accepts. Panels zero and two had 412 and 434 of 33040, exceeding 330. Only padding 64 accepted a wrong known identity (15 exposures).

Block 12 mean at 32 bits was the only arm meeting both error limits in every rolling panel. Unfamiliar counts were 297, 102 and 287. Pair errors were 6050, 1474 and 1716 per 856240. It reduced recurring errors by 158 versus original but lost 282 correct hits. No local arm exceeded its matched padding control for rolling hits. Global 64 passed first galleries in aggregate but missed rolling recognition. These are correlated development comparisons with one seed. No independent validation.
