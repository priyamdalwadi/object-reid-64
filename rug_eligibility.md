# Additional same-type development and blind panel

Both agents reviewed acquisition and eligibility only. Use [ABO](abo.md) catalog spins. This extends the study to more objects in one type. Keep all four existing development types and their failures. Earlier rug results motivated studying this type, so category selection is informed. No recycling earlier test objects.

Freeze one eligible spin per [unused component](spin_capacity.md), lowest SHA256 of spin, sort by SHA256 of rug-v1/ plus spin. Assign 0-47 fit, 48-87 calibration and 88-144 blind. Pin IDs, family digest of sorted comma-joined spin IDs and frames 0 through 63 step 9 before acquisition. Index 18 is a nominal 90 degree rotation. Snapshot earlier ABO image hashes before downloading. Only frame integrity and duplicate checks may read blind images. No scoring.

Require all eight frames to exist and decode. Retry transient network errors and stop on unresolved errors. Keep repeated frames within the same spin. Exclude a candidate if any frame exactly matches a prior local ABO image or an earlier retained candidate. Incomplete or excluded candidates never block later ones. Flag 256-bit horizontal difference hash distance <=4 against those same prior sets and retain. Do not replace excluded objects or change roles. Below 23 blind families the 22-entry open-set check is incomplete. Freeze the resulting manifest before any training and obtain separate reviews before further experiments.

## Acquisition

[Roles](rug-roles.csv) pinned at 47703d2. Snapshot of 15400 earlier files with SHA256 and perceptual hashes stored locally, SHA256 26839dcc3fb0a6796b0e17e12f2bbe3bcd439cc4f1822885835d4f9d34b487ff. [Eligibility](rug-eligibility.csv) and [manifest](rug-manifest.csv) from rug_fetch.py. Manifest SHA256 1f4718d5fb684b26b2931e53e6f7eda734f7134b064ee36e030bc88558951670. All 1160 views passed, no exclusions, repeats or near flags. Fit 48, calibration 40, blind 57. Hash checks cannot prove physical uniqueness. Use pinned files for replay since the inventory and local snapshot are time dependent. Image content stays local.
