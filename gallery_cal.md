# Calibration transfer across galleries

Two reviewers approved six development arms. Motivated by [gallery-aware uncertainty](https://arxiv.org/abs/2408.14229) and our prior [gate study](two_way.md). Freeze seed 2026, ID30, packed 64-byte entries, two-way offsets and gap weight 0.5. Test all three physical panels without reserve access.

1. Original first calibration gallery, 6116 nonmate pairs and 236 unfamiliar probes.
2. Pool all 140 rolling calibration galleries, 856240 pair exposures and 33040 unfamiliar exposures. They repeat identities.
3. For each actual gallery score the 280 disjoint calibration probes as unfamiliar against only its 22 enrollments. Use the resulting 6160 nonmate pairs. This is gallery-conditioned and requires recalibration on membership change. Never estimate a threshold from an evaluation probe.

Cross each with inclusive 24/6116 or 36/6116 pair fractions (allow 24 or 36 in first and adapted, 3360 or 5040 pooled). Separately calibrate top plus half gap for strictly below 1% unfamiliar accepts (allow 2, 330, 2 respectively). Move thresholds above the next score including ties. Keep invalid denominators. Verify both controls, first and rolling results, raw-only ceiling, directions, panel stability, threshold dispersion and extra calibration resources. Sparse tails may destabilize adaptation even when the gallery is representative.
