# Calibration on Amazon Berkeley Objects

Both reviewers approved this exploratory comparison for both datasets before scoring. Reuse the [frozen data, preprocessing and probe schedules](abo.md). Focus on original 64-byte records, the strongest chair ranker. No extra per-object information.

Five fixed folds hold out whole query IDs. Group likely variants by sneaker brand and the Rivet Fun chairs. Fit separately by dataset and view schedule on training IDs and training galleries only. Evaluate held-out queries against the full gallery (22 or 60, including shared distractors). Remove the true ID and recompute for unknowns. Training galleries are smaller. These previously inspected data cannot serve as fresh validation.

All rules require a unique winner. Use the lowest raw threshold yielding strictly below 1% singleton false matches in training. Compare four policies.

1. Raw only raises this floor enough for below 1% unknown accepts.
2. Gap adds a minimum top minus runner-up at the initial floor.
3. Cohort adds a minimum top minus mean of others at the initial floor.
4. Joint searches the initial floor and each higher training unknown maximum plus one floating point step, adding a gap.

At each floor use the least nonnegative extra cutoff yielding below 1% training unknown accepts. Maximize training correct accepts, breaking ties by lower training unknown count then lower floor. Test without adjustment. Report singleton wrong pairs above the raw gate independently of gallery filters. Also compute a diagnostic recognition ceiling at a single global raw cutoff satisfying the pooled pair constraint, using test labels for this bound only. Failures are expected from overlapping scores, extreme-value calibration and gallery size shifts.
