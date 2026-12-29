# Conditioning match scores on appearance

Two reviewers approved this development study. [Score fusion with quality information](https://pubmed.ncbi.nlm.nih.gov/18084063/) motivates testing whether the available cues should be weighted differently for textured or colorful items. This uses appearance proxies and a discriminative model. No ground truth image quality is available.

Repeat [fixed transfer](fixed_transfer.md) with the smooth head. From each serialized gallery tail and each query profile read the four rows of lightness, a, b and horizontal edge strength. Ignore rows with lightness code zero. Use mean edge code, population SD of lightness and square root of mean squared chroma distance from (128.5,128.5). The [encoder](quarter_extract.py) maps neutral 128 to 1 + 254 times 128/255 before rounding, approximately 128.5. One row gives zero SD. Stop for missing comparisons as in the original study.

Standardize these three summaries separately per role on 240 training records and 480 training queries, using unit scale at zero variance and neutral standardized value if missing. Append half tanh of those standardized summaries plus their products with tanh of each original standardized comparison. Keep the original linear features. Compare neither, query, gallery, and both (15, 63, 63, 111 coefficients excluding intercept). No additional rescaling. Keep the same regularization and recalibrate both gates per arm. Verify control, byte identity, drift, ranking, error counts and [separate diagnostic bounds](gate_limit.md). Query main effects shift all candidates together. Gallery effects can make certain objects attractive regardless of identity. The training categories might not represent the range encountered elsewhere.

## Results

[Decisions and separate ceilings](cue-mix.csv), [appearance shifts](cue-mix-drift.csv), [fit checks](cue-mix-fit.csv). Original counts and gates reproduced. Every comparison input matched the existing 64-byte pipeline. The scorer coefficients including intercept use 128, 512, 512 and 896 shared bytes respectively, plus 48 bytes of standardization statistics for each new role.

| Conditioning | Original hits /11088 | Original unfamiliar /10080 | Original false pairs /454608 | Extra hits /17028 | Extra unfamiliar /62858 | Extra false pairs /1740464 |
|---|---:|---:|---:|---:|---:|---:|
| None |9218|13|1452|9593|596|8514|
| Query |8901|13|1386|9738|728|12320|
| Gallery |8413|5|1276|9583|563|11616|
| Both |8525|13|1144|9720|645|12496|

Every new arm removed the seven extra wrong known accepts but increased extra false pairs. The first extra galleries also had more unfamiliar accepts, moving from 5/598 to 14, 11 and 13 respectively. Gallery conditioning improved rolling extra ranking from 16719 to 16730, while the other arms lost ten and three rankings. No new arm met all goals. Keep the control.

Pillow and fixture query edge strengths averaged 1.84 and 1.56 training standard deviations above the training mean. With both sets of cues, rolling unfamiliar accepts fell from 319 to 180 on stools but rose from 73 to 254 on pillows. These are correlated trials and the drift does not establish causality. The stool hindsight ceiling rose from 1430 to 1908 but still missed 2506 required. No extra panel achieved the target under its separate diagnostic ceiling.
