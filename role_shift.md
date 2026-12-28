# Sensitivity to training and calibration roles

Two reviewers approved this development audit motivated by [domain generalization evaluation](https://arxiv.org/abs/2007.01434). Freeze the [24-color logarithmic comparator](kernels.md), seed 2026, 64 bytes, same two-way normalization, raw allowance 24 and independent half-gap rule. Keep each evaluation panel and order fixed.

Compare original assignments and their reverse. Reuse ungated matrices for a given training and setup group only, reversing the two remaining panels and fitting fresh gates. Also compare two complementary mixtures. Within both non-test groups take even slots for setup and fitting, odds for calibration, then reverse. From each source take the first six complete setup IDs, leaving 64 for fitting. Interleave both sources in cyclic order in every role (11 each in first calibration gallery). Refit all transforms, supports and gates. Keep all views of a given identity together.

Verify original counts, disjointness, paired changes, directions and concentration by ordered source and target with opportunity counts. A few lookalikes might dominate repeated exposures. Changes conflate calibration composition and feature learning. Never select a role assignment by its result. No independent or reserve evaluation.

## Findings

[Runner](role_shift.py), [counts and paired changes](role-shift.csv), [ordered errors](role-shift-pairs.csv). Run from CameraLab after the binning study. The original counts reproduced. Each fold contained 420 distinct IDs. The top5 column sums the five largest ordered confusion counts within each panel when pooled. An opportunity is a shift with source absent and target enrolled. Rates use both directions including invalid exposures. Slot indices are local to each panel.

| Assignment | First hits /132 | First unknown /708 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 | Wrong known | Unknown by panel /33040 each |
|---|---:|---:|---:|---:|---:|---:|---|
| Original |109|7|15227|907|11858|0|240, 43, 624|
| Reversed |112|11|15435|2188|8470|25|885, 545, 758|
| Even training |118|14|15200|1643|17864|15|312, 232, 1099|
| Odd training |113|10|15952|2008|15708|15|611, 481, 916|

Panel two exceeded 330 unknown accepts under every assignment. Group the ordered errors by panel, source and target and count how many distinct assignments show each. Of 56 distinct ordered confusions on panel two, 14 recurred under all four assignments. They account for 483/624 original errors, 481/758 reversed, 559/1099 even and 495/916 odd. The five most frequent pairs in each assignment each failed on all 44 possible exposures. Panel zero had 12 recurring pairs out of 64 and panel one had two out of 48. These counts reflect repeated searches, not hundreds of independent failures.

Both split sensitivity and persistent lookalikes matter. The reversal more than doubled total unknown accepts even as pair errors fell. None meets all targets. Keep the original protocol. Next examine recurring pairs for shared appearance or annotation issues without removing difficult trials. No reserve access.
