# Calibration transfer across galleries

Two reviewers approved six development arms. Motivated by [gallery-aware uncertainty](https://arxiv.org/abs/2408.14229) and our prior [gate study](two_way.md). Freeze seed 2026, ID30, packed 64-byte entries, two-way offsets and gap weight 0.5. Test all three physical panels without reserve access.

1. Original first calibration gallery, 6116 nonmate pairs and 236 unfamiliar probes.
2. Pool all 140 rolling calibration galleries, 856240 pair exposures and 33040 unfamiliar exposures. They repeat identities.
3. For each actual gallery score the 280 disjoint calibration probes as unfamiliar against only its 22 enrollments. Use the resulting 6160 nonmate pairs. This is gallery-conditioned and requires recalibration on membership change. Never estimate a threshold from an evaluation probe.

Cross each with inclusive 24/6116 or 36/6116 pair fractions (allow 24 or 36 in first and adapted, 3360 or 5040 pooled). Separately calibrate top plus half gap for strictly below 1% unfamiliar accepts (allow 2, 330, 2 respectively). Move thresholds above the next score including ties. Keep invalid denominators. Verify both controls, first and rolling results, raw-only ceiling, directions, panel stability, threshold dispersion and extra calibration resources. Sparse tails may destabilize adaptation even when the gallery is representative.

## Results

[Runner](gallery_cal.py), [panel and direction counts](gallery-cal.csv), [cost](gallery-cal-cost.csv). Run from CameraLab after the two-way study. Both controls reproduced. All 420 identities were distinct across roles in each fold. The cross-gallery scores for the first 22 entries matched direct scoring at absolute tolerance 1e-8. Ranks stayed at 18064/18480. Repeated exposures are correlated.

| Calibration | Allowance | First hits /132 | First unknown /708 | First false pairs /18348 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 | Correct above raw floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First |24|105|7|95|14375|802|10384|16496|
| Pooled |24|99|6|96|13422|530|10296|16689|
| Adapted |24|111|30|263|15820|3440|34537|17520|
| First |36|105|7|175|14375|824|19954|16843|
| Pooled |36|99|6|144|13422|530|15774|17129|
| Adapted |36|111|30|368|15820|3443|48671|17615|

Adapted 24 yielded 85.61% rolling recognition but 3.47% unknown accepts and 1.34% false pairs. First galleries missed all three targets. There were 29 wrong known accepts in each adapted arm and zero otherwise. Every panel violated the unknown budget (1004, 1649, 787 per 33040 for adapted 24). Across shifts, panel standard deviations ranged from 0.17 to 0.22 for the adapted 24 pair floor and 0.39 to 0.76 for confidence. The unfamiliar calibration objects come from a different visual cluster than the gallery. Their scores appear too low to represent within-cluster lookalikes. Pooled 24 increased raw eligible hits yet lost 953 accepted hits versus first 24.

The adaptive variant requires an extra 1850520 shared bytes of calibration features and query offsets with these array types, plus two gallery cutoffs. The PC took 5.9 to 6.1 ms for one 6160-pair setup and cutoff calculation per panel with features and offsets available, excluding extraction and offset computation. Its false-pair rate is gallery-conditioned. No edge or independent validation. Retain the original control.
