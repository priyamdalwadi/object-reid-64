# Predict confidence cutoffs from the 64 stored bytes

Two agents reviewed this development experiment. [User-specific thresholds](https://www.cse.msu.edu/~rossarun/pubs/RossUserSpecific_ICIP02.pdf) and [our privileged limits](template_veto.md) motivate learning a shared rule that uses no evaluation labels or angle inputs. Under the calibrated raw floor, even the privileged start-specific cutoff reached only 84.49%. This measures how much of the gap can be recovered.

Freeze assisted full KISS including 240 original fitting IDs, 48 disjoint references and raw calibration cap 1441/411840. For a consistent sign basis, train confidence separately on all 252 former original evaluation products at start zero (251 families, now exclusively training). Use all 42 cyclic galleries of size 22 and both sides per panel. Weight each search 1/84, total one per source. Positive only for unique correct known winners. Keep 240 original calibration products separate. Evaluate only on all four starts of the 387 extra development IDs. Check family separation and rank and raw parity.

Fit C=1 logistic on standardized top plus half gap alone or append the winning fingerprint's two signed neural blocks divided by square roots of their widths, its standardized 16 Lab bytes, or both. Train-only scaling, leave zeros for missing bands before standardization. Require positive score slope. Calibrate above all unfamiliar calibration winners. Express the logit test as a per-record cutoff on top plus half gap, computed on demand. Check decision parity and report cutoff variation. No persistent per-ID state beyond the same 64 bytes. The 400 inputs can overfit and Lab can encode category. Report first and rolling counts and strict retrospective unfamiliar budget with unchanged raw floor. Preserve >=85% correct accepted and both <1% limits. No independent validation.

## Findings

[Code](template_bias.py), [decisions](template-bias.csv), [cutoffs](template-bias-spread.csv), [retrospective budget](template-bias-budget.csv). Fixed a stale loop variable before aggregation. All decision and rank checks passed. Raw pair errors were 379/67408 first and 46156/6961856 rolling across arms.

|Bias|First correct /704|First unfamiliar /2392|Rolling correct /68112|Rolling unfamiliar /251432|Wrong known|Hindsight correct under unfamiliar limit|
|---|---:|---:|---:|---:|---:|---:|
|None|475|17|39032|1600|0|42408|
|Signs|483|30|41259|2087|0|42646|
|Lab|508|45|43563|4695|22|30787|
|Both|508|41|43578|4749|22|30428|

Signs gained 2237 and lost 10 rolling hits, but exceeded 1% unfamiliar accepts on first galleries. At a comparable retrospective budget the gain shrank to 238. The mean within-panel cutoff SD across starts rose from 0.25 with signs to 2.05 with Lab alone. Color-based shifts were too aggressive. Reject all replacements. Repeated gallery decisions are dependent. No fresh validation.
