# Combining corrected scores on one 64-byte gallery

Two reviewers approved this exploratory follow-up to [robust scoring](soft_tail.md). Inspired by [weighted classifier combination](https://dspace.cvut.cz/entities/publication/829206e1-4e28-4091-b0a7-14f2455efaff), combine corrected native and maximum logits with weights 0, .25, .50, .75 and 1 on maximum. Compare the original heads and the previously inspected asinh pair (a=1 native, a=2 maximum). Both consume the very same PP16 gallery and reference features. Apply each head's support corrections separately before mixing. Preserve invalid masks, refit standard first calibration gates for each weight, no reserve access.

Check endpoint parity, finite valid logits, scales, paired gains and losses, false accepts and per-panel outcomes. Unequal scale may dominate. The two heads share feature extraction but need separate matching arithmetic. Selection on previously examined outcomes precludes confirmation.
