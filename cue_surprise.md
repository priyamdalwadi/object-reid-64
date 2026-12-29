# Does the match stand out across cues?

Rank fusion is established in [BEAT](https://www.idiap.ch/webarchives/sites/beat-eu.org/deliverables-public/d3.1-description-of-initial-reference-biometric-systems.pdf#page=27). Earlier gallery_center normalized total scores and consensus used contributions versus one rival. Here hold the dual_gate primary winner and raw screen fixed and compare each of its seven scaled-head contributions to the other 21 current gallery entries.

Both reviewers approved this development study. Repeat [consensus](consensus.md) roles, C=1 training on 252 products only, weight 1/84, original calibration above all unfamiliar confidence scores per arm, first and rolling 22-ID galleries. Reproduce scaled_score and lr4. Add to lr4 either log midrank (primary, one plus number strictly above plus half ties), standardized difference from rival mean (population SD floored at .25 logits), or both plus log floored SD. Reviewers expect rank to be more stable than z for near-constant inputs, with overfitting risk for the full combination.

Verify primary rank, eligibility and false pairs unchanged, report paired changes by fold and angle and retrospective confidence-only ceilings. Same 64 bytes per ID, >=85% correct accepted at measured +/-90 with both error rates <1%. No independent test.

## Results

Both control series reproduced. The post-run lr4 check initially read the repository instead of the run directory. Corrected the path and verified the saved 64 rows separately against consensus. All methods ranked 66857 first, made zero wrong known accepts and had 17908/3447136 raw false pairs rolling, 415/66704 first. [Panel and paired counts](cue-surprise.csv), [fits](cue-surprise-fit.csv), [hindsight](cue-surprise-budget.csv).

|Rule|First correct /1408|First unknown /1688|Rolling correct /68112|Unknown folds /46632 and /45040|Hindsight correct|
|---|---:|---:|---:|---:|---:|
|Scaled score|1027|19|48359|518 + 360|48719|
|lr4|958|9|44301|347 + 207|49136|
|Rank|768|3|34297|176 + 114|49384|
|Z|883|5|38747|156 + 434|43697|
|Combined|586|0|25322|11 + 52|46372|

Rank removed 588 unfamiliar accepts but dropped 14062 genuine hits without adding one. Even choosing its cutoff separately with access to evaluation labels under the strict per-fold unfamiliar budget only gives 72.50%, below 57896 required. Repeated galleries are dependent. The confidence change alone cannot close this gap. Retain the global control.
