# Does the match stand out across cues?

Rank fusion is established in [BEAT](https://www.idiap.ch/webarchives/sites/beat-eu.org/deliverables-public/d3.1-description-of-initial-reference-biometric-systems.pdf#page=27). Earlier gallery_center normalized total scores and consensus used contributions versus one rival. Here hold the dual_gate primary winner and raw screen fixed and compare each of its seven scaled-head contributions to the other 21 current gallery entries.

Both reviewers approved this development study. Repeat [consensus](consensus.md) roles, C=1 training on 252 products only, weight 1/84, original calibration above all unfamiliar confidence scores per arm, first and rolling 22-ID galleries. Reproduce scaled_score and lr4. Add to lr4 either log midrank (primary, one plus number strictly above plus half ties), standardized difference from rival mean (population SD floored at .25 logits), or both plus log floored SD. Reviewers expect rank to be more stable than z for near-constant inputs, with overfitting risk for the full combination.

Verify primary rank, eligibility and false pairs unchanged, report paired changes by fold and angle and retrospective confidence-only ceilings. Same 64 bytes per ID, >=85% correct accepted at measured +/-90 with both error rates <1%. No independent test.
