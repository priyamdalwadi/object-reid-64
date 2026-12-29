# Reallocating eight bytes to SigLIP

[Multi-feature hashing](https://www.sciencedirect.com/science/article/pii/S1047320322000220) combines different feature sources. Our [view audit](view_cues.md) found a stronger SigLIP preference for the missing mate on thin pillow enrollments. This motivates a fixed change of allocation across every category. Both reviewers approved prior to training.

Reproduce [excluded](category_drop.md) cached counts. Compare its 184/128 DINO/SigLIP bits with 120/128 plus 64 zero bits and 120/192, all using 64 bytes including unchanged color, edge and aspect. Keep original corrected prefixes. Generate 64 additional Gaussian directions (2027) from the same learned SigLIP metric, separate bank correction using the same admitted training images, unit query and normalized signs per block, 2:1 original to extra SigLIP score. This tests the added block with its correction. Verify metric reconstruction, record sizes, prefix parity and opposing order. Refit heads and original grouped gates per arm. No threshold selection on evaluation.

Report all eight category exclusions, first and rolling 22-record galleries, measured catalog +/-90 from two opposing views, 85% correct accepted and below 1% each pair and absent errors. Compare ranks, acceptance and rejections by thinness as in view_cues. Prediction is better thin enrollment rankings over padding with possible loss of fine distinctions versus original. Development only.

## Results

Run sig_budget.py from CameraLab after neighbor_cache and sig_budget_check.py from the repository. [Aggregate results](sig-budget.csv) passed original count parity, record and paired checks. Thin codes are -1 total, 0 neither, 1 only the enrolled record, 2 only the probe, 3 both. True enrollment geometry is diagnostic only.

Rolling | Correct / 68112 | Absent accepted / 91672 | False pairs / 3447136 | Top 1 | Wrong known
---|---:|---:|---:|---:|---:
Original | 56141 | 2987 | 7876 | 66254 | 145
Padded | 55613 | 2493 | 9086 | 66221 | 140
Extra SigLIP | 55991 | 3222 | 9284 | 66237 | 184

First galleries gave 1175, 1173 and 1165 correct of 1408, 48, 43 and 43 unfamiliar accepts of 1688, and 181, 188 and 193 false pairs of 66704. All failed. Repeated galleries share probes.

The new block recovered 378 correct decisions over padding at a cost of 729 additional unfamiliar accepts. Relative to original it gained 960 and lost 1110 correct decisions. It gained 175 and lost 192 correct first ranks. Thin enrollment pillow rank actually fell from 2062 to 2047 of 3212 versus padding. In this stratum the extra arm cleared the raw gate for only 44 of 2047 correct leaders. Across all pillow views, 2527 of 2530 unfamiliar accepts involved two non-thin views. The proposed allocation does not resolve this conflict. Keep the original model and preserve the independent reserve.
