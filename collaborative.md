# Is the winning record necessary to represent this query?

[Zhang et al.](https://www4.comp.polyu.edu.hk/~cslzhang/paper/conf/iccv11/CRC_RLS_final.pdf) use collaborative representation with regularized least squares. Test a related confidence signal. Both reviewers approved before running. Same [eight excluded fits and 8-field baseline](neighbor_profile.md), fixed raw floor and winner, logistic cross fitting, separate hindsight audit and 64-byte records.

Normalize each neural branch separately, query to unit norm and decoded signs divided by square root of width. Subtract the same mean of 22 templates from all including query. Fit query as a linear combination of these centered templates with squared error plus lambda times squared coefficient norm. Compare lambda 1 (primary) and 0.1 separately. Add four inputs per branch to baseline. Use coefficient at the original winner, lead over largest other coefficient, unpenalized residual norm, and increase in penalized objective after dropping that column with fixed centering. Check nonnegative increase and compare with direct refits. Audit coefficient magnitudes, near duplicates and runtime. A competing similar template may dilute evidence. No per-ID auxiliary state. Same first and rolling objectives, no independent access.

## Results

Run collaborative.py from CameraLab after neighbor_cache.py. Original counts reproduced. See [lambda 1](collab-one.csv), [lambda 0.1](collab-tenth.csv), [bounds at 1](collab-one-bounds.csv), [bounds at 0.1](collab-tenth-bounds.csv) and [runtime](collab-runtime.csv). First denominators 1408 and 1688. Rolling denominators 68112 and 91672. All arms have the same 614/66704 first and 31306/3447136 rolling false pairs.

|Inputs|First correct / unfamiliar|Rolling correct|Unfamiliar|Wrong known|First hindsight|Rolling hindsight|
|---|---:|---:|---:|---:|---:|---:|
|Eight|1126 / 31|52874|1925|87|1136|51001|
|Lambda 1|1087 / 31|51148|1799|34|1138|50750|
|Lambda 0.1|1096 / 36|51334|1760|33|1139|50660|

Reject both. The smaller penalty produced 347 gains and 1887 losses, with 388 unfamiliar accepts prevented and 223 added. The pooled label-aware limits agreed with and without local pair caps. Neither approached the 57896 required rolling hits. Direct deletion checks passed on 36912 branch comparisons per arm. Maximum absolute coefficient rose from 0.508 to 0.781 with the smaller penalty. Across repeated calibration and evaluation galleries 1009/4263336 within-branch template comparisons reached cosine 0.90. Batched PC feature computation including direct checks took about 3.1 seconds per arm over 774184 searches. This excludes encoding and head training and does not measure live latency. No independent data used.
