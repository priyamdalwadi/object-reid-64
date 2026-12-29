# Partial centering without variance scaling

Two agents approved nine development settings after [full normalization](panel_norm.md) rejected most known queries. [CSLS](https://arxiv.org/pdf/1710.04087) motivates subtracting average similarity. Use the same training-only 12 reference families and all unadjusted logits for support. Compare raw with subtraction of 0.25 or 0.5 times the panel, query or candidate mean, or times half the sum of query and candidate means. No division by standard deviation. Keep complete support requirement and 64 bytes. Freeze possible scores before gating and refit the pooled pair and one-ID thresholds separately per arm. Verify raw parity, unchanged panel and query rankings and gaps, paired differences, unique offenders and panel errors. This could reduce common-object false accepts or penalize genuine queries. No holdout use.

## Results

[Runner](panel_center.py), [all counts](panel-center.csv). Original counts reproduced. Query and panel shifts preserved ordering and gaps. Every correction met the pooled development point thresholds on both checks, but all lost recognition compared with the unadjusted head. None solved panel variation.

Candidate centering at 0.25 removed 41 of 57 rolling unfamiliar accepts and reduced distinct offenders from six to two. It gained 111 and lost 413 genuine hits, yielding 9878/11088. Sofas alone lost 319 net hits (1047/1848) and had 968/75768 pair errors. Symmetric at 0.25 recovered more overall (9995/11088), with 18 unfamiliar accepts and 2288 wrong pairs. No change deserves a transfer claim. Shared reference costs follow [full normalization](panel_norm.md).
