# Do several rivals predict a false acceptance?

Both protocol and feature reviewers approved eight development arms. Related work includes [gallery-aware uncertainty](https://arxiv.org/abs/2408.14229) and [temperature scaling for unfamiliar inputs](https://arxiv.org/abs/1706.02690). No input perturbations or probability interpretation. Unlike the earlier whole-gallery means, test emphasis on a handful of close competitors.

Freeze [two-way](two_way.md) seed 2026, 64 bytes, measured side views, all three development panels, first and 140 rolling galleries, unchanged winner and pair floor allowing 24 nonmates per 6116 on calibration. For winner score s, use confidence s + 0.5 (s - r). Let r be the mean of the strongest k other valid scores for k in 1 (control), 2, 4, 8, or T times logsumexp of all valid rivals divided inside the exponential by T for T in 0.5, 1, 2, 4. Use stable evaluation without count normalization. Use competitors before pair gating. Reject tied winners and trials with insufficient competitors. Recalibrate confidence alone above third largest of all 236 unfamiliar first-calibration probes per arm, blocking threshold ties. No reserve access.

Smoothing may help when the runner-up is noisy but hide a dangerous lookalike. High temperature can favor smaller galleries. Report sizes, control parity, unchanged pair errors and ranks, raw-only ceiling, both directions and paired changes.

## Results

[Runner](opponents.py) and [paired counts by direction and panel](opponents.csv). Run from CameraLab after the two-way pipeline. Original counts reproduced. All arms ranked 18064 of 18480 correctly with 10384 of 2568720 false pairs. 66 of 420 galleries had fewer than 22 available slots. The same objects recur across shifts.

| Rival rule | First hits /132 | First unknown /708 | Rolling hits /18480 | Rolling unknown /99120 | Wrong known accepted |
|---|---:|---:|---:|---:|---:|
| k1 |105|7|14375|802|0|
| k2 |103|7|14338|744|0|
| k4 |105|9|14451|849|22|
| k8 |104|10|14565|979|29|
| T0.5 |105|7|14364|742|0|
| T1 |105|8|14456|817|14|
| T2 |105|10|14533|996|29|
| T4 |105|11|14544|1062|29|

The eight-rival mean gained 347 and lost 157 genuine hits but added 317 and removed 140 unfamiliar accepts. Two panels exceeded 1% (349 and 377 of 33040 each), as did first galleries pooled. All 29 wrong known accepts occurred in panel zero. T0.5 reduced unknown accepts by 60 with 11 fewer correct accepts. Keep the control.

Even a perfect confidence veto after this fixed raw floor could recover only 16496 correct rolling and 120 first. Panel one alone could recover at most 5016/6160, below 85%. Improving this panel requires changing the pair scores or their calibration. No independent validation.
