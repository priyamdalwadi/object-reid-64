# Projection and sign loss in the shape fingerprint

Two reviewers approved this development study. [Sign-full random projections](https://arxiv.org/abs/1805.00533) motivate separating projection loss from sign loss. The previous [float comparison](reconstruct.md) used another fingerprint and only the first galleries. Here freeze [the shape configuration](texture.md), including four-direction half-strength setup transforms, the 32 auxiliary bytes (24 appearance, two neural agreement, two padding and four shape) and their decoded values. Reuse every panel and all shifts. No reserve data.

Within each neural branch subtract the enrollment mean, normalize each opposing view, average and normalize. Use role-centered normalized single side probes. Compare:
* S uses the original 160 DINO or 96 SigLIP Gaussian signs, cosine of a unit sign vector with the continuous normalized projected query.
* P stores projected float32 normalized coordinates and uses cosine in that same projected space.
* F uses float32 normalized coordinates without the Gaussian projection, retaining the same setup transform.

Run SS, PS, SP, PP, FS, SF and FF in DINO/SigLIP order. Use identical decoded compensation and clip to [-1,1]. Refit the logistic head and nested gates for each arm by the previous recipe. Check packed parity and record sizes, per-branch score distributions and clipping. Report original and all correlated shifts. Separately measure [hindsight sum limits](ceilings.md) using pooled pair and unfamiliar budgets, with no use of those thresholds in evaluation. Float arms are diagnostics only. Extra precision may improve ranking without separating unfamiliar lookalikes.

[Run bitloss.py](bitloss.py) from CameraLab after the studio shape study. [Panel results](bitloss-summary.csv), [score statistics](bitloss-audit.csv), [hindsight](bitloss-hindsight.csv). Packed features and all 22 control summaries reproduced.

| Branches | Bytes | First correct /440 | First unfamiliar /827 | Correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Rank /46068 | Hindsight correct /46068 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SS |64|352|9|35223|725|7649|45713|36488|
| PS |684|353|10|35059|726|7656|45728|36474|
| SP |436|352|9|35152|760|7300|45725|37066|
| PP |1056|351|9|34687|706|7305|45743|36951|
| FS |3116|352|9|35022|715|7596|45752|36665|
| SF |3124|346|9|35002|673|6676|45776|37028|
| FF |6176|344|9|34714|652|6964|45771|37244|

FF gained 58 first ranks and removed 73 unfamiliar accepts but lost 509 correct accepts. Even the best sum-gate hindsight result was below 39158. Restoring neural precision alone does not close this development gap. The handcrafted fields stayed quantized throughout.

## Relative features

Two reviewers approved this exploratory experiment. Inspired by [relative representations](https://arxiv.org/abs/2209.15430). Use each of 12 disjoint setup objects in the same order as a landmark in both roles. For each neural branch apply the existing setup transform and role centering. Normalize each view, average both role views for a setup ID then normalize again. No side selection based on the test query.

Test full SS, shortened 96/64 prefix bits plus 12 padding bytes, each width with two sign-derived relative scores, and shortened with explicit 12 bytes of landmark similarities. Preserve 32 auxiliary bytes. For derived scores compare packed enrollment signs with setup enrollment signs by cosine. Compare continuous projected queries with projected normalized side landmarks. Explicit scores use unprojected centered vectors after the setup transform. Encode each enrollment cosine s as 8 + round(7 sign(s) sqrt(abs(s))) after clipping to [-1,1]. Invert the companding after decoding. Reserve zero for invalid, assert valid inputs. DINO high nibble, SigLIP low. Continuous query profile. Compare profiles using cosine after subtracting the mean of 12 scores per role, with zero fallback below norm 1e-12. Keep the two ordinary neural scores compensated as before. Preserve original training and nested gates, verify baseline and report shared storage, arithmetic, saturation and correlated results. No independent evaluation. Setup objects may not span distinctive shape differences.

[Run landmark.py](landmark.py) with the same inputs. [Results](landmark-summary.csv), [shifts](landmark-shifts.csv), [reference costs](landmark-audit.csv). All 1167 spin IDs were distinct including 120 setup identities. Full control reproduced all published panel summaries. Every record was 64 bytes.

| Layout | First correct /440 | First unfamiliar /827 | All correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Extra shared bytes per panel |
|---|---:|---:|---:|---:|---:|---:|
| Full |352|9|35223|725|7649|0|
| Short padded |357|9|35823|854|7317|0|
| Full derived |342|10|33872|752|7965|12672|
| Short derived |347|10|33871|661|7415|7920|
| Short explicit |349|10|34930|766|6769|147456|

The two derived modes add 3072 and 1920 projected reference products per query respectively, plus the sign comparisons per gallery entry. Explicit adds 18432 products per query. Each relative method also takes two length-12 comparisons per candidate. Extra storage includes both roles. 65/25128 explicit codes used an extreme bin. No relative arm improved recognition over its width control. The shortened control gained 600 hits but added 129 unfamiliar accepts.

## Paired projection sensitivity

Two reviewers approved a follow-up diagnostic. Reproduce 2026 first. Repeat full and short padded on seeds 2027 through 2034, without selecting any seed. Preserve the original quarter_final.py generation: reset the NumPy default RNG at each branch and draw a float32 Gaussian matrix of width 256 or 128 by casting the normal draws. No QR is used in this baseline. Shared random streams induce dependencies between branches. Use literal 160/96 and 96/64 prefixes. Keep 32 auxiliary bytes unchanged, including shape, and pad every record to 64 bytes. Refit the same original nested classifiers and gates per width and seed. Report paired differences and ranges on original and rotated galleries. This measures projection sensitivity on reused data, not population uncertainty.

[Run seedwidth.py](seedwidth.py), [all panel counts](seedwidth-summary.csv), [short minus full paired counts](seedwidth-change.csv). Seed 2026 regenerated both stored matrices, sign codes and all 44 prior panel and pooled summaries. The first seed was used in earlier design. The eight other seeds gave these mean percentages, with minimum and maximum in parentheses.

| Scope and width | Correct | Unfamiliar | Wrong pairs |
|---|---:|---:|---:|
| Original full |78.95 (77.73-80.45)|1.149 (0.967-1.330)|0.185 (0.171-0.204)|
| Original short |78.58 (77.27-80.45)|1.134 (0.967-1.330)|0.190 (0.179-0.201)|
| All full |74.72 (73.72-75.74)|0.777 (0.735-0.811)|0.239 (0.220-0.270)|
| All short |74.46 (73.07-75.38)|0.777 (0.690-0.886)|0.242 (0.225-0.287)|

Short had more all-shift hits in only three of eight fresh projection draws. The earlier gain of 600 reversed to a mean loss of 119 trials. Neither width passed all criteria on any of nine seeds for either pooled scope. These are the same objects under different random projections. No independent objects were scored. The original experiment alone overstates the evidence for shortening.
