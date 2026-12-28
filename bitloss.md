# Projection and sign loss in the shape fingerprint

Two reviewers approved this development study. [Sign-full random projections](https://arxiv.org/abs/1805.00533) motivate separating projection loss from sign loss. The previous [float comparison](reconstruct.md) used another fingerprint and only the first galleries. Here freeze [the shape configuration](texture.md), including four-direction half-strength setup transforms, the 32 auxiliary bytes (24 appearance, two neural agreement, two padding and four shape) and their decoded values. Reuse every panel and all shifts. No reserve data.

Within each neural branch subtract the enrollment mean, normalize each opposing view, average and normalize. Use role-centered normalized single side probes. Compare:
* S uses the original 160 DINO or 96 SigLIP Gaussian signs, cosine of a unit sign vector with the continuous normalized projected query.
* P stores projected float32 normalized coordinates and uses cosine in that same projected space.
* F uses float32 normalized coordinates without the Gaussian projection, retaining the same setup transform.

Run SS, PS, SP, PP, FS, SF and FF in DINO/SigLIP order. Use identical decoded compensation and clip to [-1,1]. Refit the logistic head and nested gates for each arm by the previous recipe. Check packed parity and record sizes, per-branch score distributions and clipping. Report original and all correlated shifts. Separately measure [hindsight sum limits](ceilings.md) using pooled pair and unfamiliar budgets, with no use of those thresholds in evaluation. Float arms are diagnostics only. Extra precision may improve ranking without separating unfamiliar lookalikes.
