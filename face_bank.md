# Subtract common features separately for each view

[Residual aggregation in retrieval](https://www.sciencedirect.com/science/article/pii/S0925231215012965) motivates comparing the order of subtraction and pooling. Both reviewers approved before training. Use [category exclusions](category_drop.md) and [sign-based bank attention](bit_margin.md). Reproduce original scores from cache and compare two refits using equal-weight unit projected views. Control corrects the normalized mean once. Treatment corrects both separately, normalizes each residual and pools. Both use half-strength correction, temperature .05 and zero-positive signs. Preserve all query inputs and appearance bytes. Two enrollment photos, 64 bytes, one catalog +/-90 query. No independent data.

Check unchanged training bank roles, own-product reference mass for cardinal bank training views, near cancellation (abort at norm below 1e-6), view swap, query and record parity, sign changes and correction cost. Report paired hits and errors against both controls, by category and mean projected opposing cosine below .5 versus at least .5 on true record for diagnosis only. Refit heads, offsets and grouped gates, report first and rolling results and hindsight separately. Require 85% correct accepted and both errors below 1%. Expect improvement for dissimilar views with risk of overweighting an uninformative side.

## Results

Run face_bank.py from CameraLab after neighbor_cache, then face_bank_check.py from the repository. Swap, unchanged query and non-neural bytes, baseline decisions and paired counts passed. [Search counts](face-bank.csv), [encoder audit](face-bank-stats.csv), [label-aware limits](face-bank-bounds.csv).

Arm | Rolling correct /68112 | Unfamiliar /91672 | False pairs /3447136 | Rank 1 | First hits /1408 | First unfamiliar /1688 | First false pairs /66704
---|---:|---:|---:|---:|---:|---:|---:
Original | 56141 | 2987 | 7876 | 66254 | 1175 | 48 | 181
Unit | 55888 | 2910 | 7722 | 66242 | 1169 | 48 | 178
Separate | 54144 | 2545 | 9196 | 66226 | 1136 | 48 | 196

Separate correction gained 610 hits and lost 2354 versus unit, introducing 190 and preventing 555 unfamiliar accepts. Only 396 known exposures had low agreement and all three approaches recognized 44. This subgroup is small and repeated. Of 21296 known pillow exposures, 21032 had high agreement. The separate arm reduced pillow hits by 1532 relative to original. Opposing view similarity does not ensure a good perpendicular match.

Unit and separate changed 0.21% and 1.63% of DINO bits and 0.24% and 2.16% of SigLIP bits versus original. Minimum pooled norms were .793 and .747. Cardinal training-bank images allocated mean own-product mass .647 and .816 for the two branches. Evaluation families are excluded from this bank. Additional batched projection and correction code took about .045 and .065 ms per record locally, excluding the existing pipeline and checks. These are not device performance estimates.

Even fitting per-split rectangular thresholds to evaluation labels and dropping the pair constraint could yield at most 52668 rolling hits for the separate arm under 916 unfamiliar accepts. The target requires 57896. Keep original. No independent test.
