# Predicting how far a match should stand out

[Quality and verification performance](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=150605) motivate measuring error by query difficulty. The [current verifier](lead_quality.md) has much higher correct acceptance on stools than pillows, yet stools also have frequent false accepts. Estimate the expected separation for each incoming query without category input.

Use the original cyclic training scores only. Average raw and confidence for true mates over present galleries (signed primary lead), subtract mean winning raw and confidence across absent galleries. Fit the same training-centered ridge .1 as probe_gallery, two targets, equal query weights within each source with mass 126 each. Freeze rank_gap and margin_gap. Subtract .125, .25 or .5 times predicted deviation from final confidence after verification (primary rank .25) or from both raw and confidence using respective outputs. Recalibrate unchanged four-start joint procedure. No other query, label or extra bytes used at inference.

Both reviewers approved and warn of false accepts on difficult views. Check zero controls, rank and gap parity, score scales, impostor tails and paired errors by predicted difficulty. Keep 387 development spins, +/-90, first and rolling 22-entry galleries, 64 bytes, >=85% correct accepted and both errors <1%. No fresh validation.
