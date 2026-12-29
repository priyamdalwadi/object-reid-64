# Conditioning query adjustments on shape

[Feature-wise modulation](https://arxiv.org/abs/1709.07871) motivates testing whether the same neural evidence implies different changes for thin views. Two reviewers approved before scoring. Use [cyclic](probe_gallery.md) query-only midpoint regression, ridge .1, total 252 equal source mass. Retain the original standardized log crop aspect and centered DINO and SigLIP inputs. With a = tanh(standardized log width/height) compare adding centered a squared, the centered product of a with the centered neural inputs (primary), or both. All statistics training only, unit fallback for zero deviation. Check control parity, preserved rank and gallery-independent pair adjustment.

Expect possible gains on thin views but framing can correlate with categories. Report paired outcomes by fold, start, and width less than half height vs other. Same joint gate sweep, separate hindsight, 387 development objects, 64 bytes, measured +/-90, >=85% accepted and both errors <1%. No new validation.

## Findings

[Counts](probe-interaction.csv), [cutoffs](probe-interaction-audit.csv), [paired by width](probe-interaction-paired.csv). Cyclic reproduced.

|Added|First correct /1408|First unknown /1688|Rolling correct /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|None|1208|19|58224|877 + 750|6666|46|55455|
|Square|1208|23|58165|861 + 780|7282|28|55298|
|Product|1186|12|56839|882 + 595|4994|20|54757|
|Both|1187|17|56690|930 + 627|6028|14|54745|

The product prevented 43 of 80 unfamiliar accepts on thin images but lost 167 net genuine hits there. Wider images accounted for 1547 of 1627 baseline unfamiliar accepts. The gain in rejection was insufficient and cost 1385 total correct hits. Even the retrospective limits decreased. No promotion or independent test. Repeated shifts share probes.
