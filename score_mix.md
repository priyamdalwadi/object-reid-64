# Combining corrected scores on one 64-byte gallery

Two reviewers approved this exploratory follow-up to [robust scoring](soft_tail.md). Inspired by [weighted classifier combination](https://dspace.cvut.cz/entities/publication/829206e1-4e28-4091-b0a7-14f2455efaff), combine corrected native and maximum logits with weights 0, .25, .50, .75 and 1 on maximum. Compare the original heads and the previously inspected asinh pair (a=1 native, a=2 maximum). Both consume the very same PP16 gallery and reference features. Apply each head's support corrections separately before mixing. Preserve invalid masks, refit standard first calibration gates for each weight, no reserve access.

Check endpoint parity, finite valid logits, scales, paired gains and losses, false accepts and per-panel outcomes. Unequal scale may dominate. The two heads share feature extraction but need separate matching arithmetic. Selection on previously examined outcomes precludes confirmation.

## Results

[Runner](score_mix.py) and [all counts](score-mix.csv). Four endpoints reproduced. Evaluation logit standard deviations ranged from 1.34 to 1.71 native and 1.31 to 1.85 maximum. Each series reuses one feature bank including the same gallery tensors and masks. Mixed inference needs the two additional warp passes versus native, plus a second small head and its support corrections. No need to duplicate the shared reference bank.

The asinh combination with 25% maximum met the pooled development targets both first (114/132 correct, 7/708 unfamiliar, 85/18348 false pairs) and rolling (15722/18480, 894/99120, 9702/2568720). Versus native asinh it gained 26 hits and lost 58, removing a net 79 unfamiliar accepts. It retained 15 wrong known accepts. It passed rolling recognition by only 14 hits. Panel 0 still accepted 475/33040 unfamiliar and panel 1 recognized 4667/6160. No setting met every panel target. Repeating identities over shifts does not give independent evidence. This is a development candidate only.
