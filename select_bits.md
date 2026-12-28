# Selecting repeatable sign features

Two reviewers approved a physical development comparison inspired by [semi-supervised hashing](https://www.ee.columbia.edu/ln/dvmm/publications/10/SSH_CVPR2010.pdf). Freeze [two-sided setup maximum and query top four](two_way.md) with both weights 0.25, pair budget 24/6116 and gap weight 0.5. Retain the 64-byte fingerprint, 160 DINOv2 signs, 96 SigLIP signs, continuous projected query and all auxiliary fields.

Compare original signs, fresh Gaussian prefixes, agreement selection and redundancy-aware selection. Per branch use the same 1024 float32 Gaussian columns in all fresh arms, NumPy default RNG seeds 511 and 512 respectively. For selection only require at least 10% of each sign in enrollment and in each query direction on complete fitting quartets. Use the native images under the aspect-augmented maps. For each bit average across directions the same-ID sign agreement probability minus different-ID agreement probability (all ordered mismatches). Select highest utility or greedily maximize utility minus 0.5 times the largest absolute Pearson correlation to any selected bit in any of the three roles. Zero is positive. Lower index breaks ties. Require enough eligible bits. The fresh prefix control uses the first columns without screening.

Select separately on the 96 map-fitting identities in each training fold and the final 128 for both reference banks, calibration and evaluation. Refit the scorer and thresholds by the previous rules. Check parity, fitting versus evaluation agreement, sign occupancy, redundancy, fold overlap, rank, direction and both error rates. Selection among 1024 directions could overfit 96 objects. No independent data.

## Results

[Run select_bits.py](select_bits.py) after the augmented and normalization studies. [Counts and gates](select-bits.csv) and [selection diagnostics](select-bits-fit.csv). The original control matched every prior count. Both branches together use 786432 shared bytes of active float32 columns. The temporary two-pool search uses 6291456 bytes of projections. The implementation retains the original fixed-width projection arrays for packing. The enrolled record is unchanged at 64 bytes.

| Method | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 | First rank /18480 | Large change /2420 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original |105|7|14375|802|10384|18064|843|
| Fresh prefix |100|6|14005|720|11066|18033|802|
| Agreement |102|6|13870|662|11814|18028|751|
| Greedy |100|5|13774|801|10538|18065|675|

Averaging equally across branches and panels, chance-corrected agreement on the final fitting groups was 0.399 for fresh prefixes, 0.439 for agreement selection and 0.431 for greedy. Evaluation values were 0.251, 0.264 and 0.262. Mean absolute evaluation correlation was 0.111, 0.117 and 0.113. The 96-ID folds shared only 19.7% of selected DINO directions and 15.0% of SigLIP directions on average for agreement, versus 18.1% and 11.9% for greedy. The selected feature sets varied despite overlapping training identities.

Both learned arms improved individual bit agreement over fresh prefixes but lost accepted hits against both controls. Greedy ranked one more correct object first than the original, yet lost 601 accepted matches. The two random controls differed by 370 hits, so a single random projection is insufficient evidence of a robust improvement. These are correlated development measurements only.
