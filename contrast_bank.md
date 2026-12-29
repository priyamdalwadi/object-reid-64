# Can view-dependent texture replace four bytes of neural signs?

[LOMO](https://openaccess.thecvf.com/content_cvpr_2015/papers/Liao_Person_Re-Identification_by_2015_CVPR_paper.pdf) combines color with texture. Our [supplement](supplement.md) measured relative vertical contrast. Here store both the typical contrast and how much it changes between faces. Two agents reviewed before training. They favor scaled errors over forgiving the whole interval, which might also admit lookalikes.

Repeat [gate sweep](gate_sweep.md) centroid, including 192-bit DINO bank updates before truncation. Full and 160-bit zero-padded controls. Renormalize the first 160 query coordinates. Keep 128 SigLIP bits, 8 face-difference bytes and 16 detail bytes. Use bytes 20-23 for four contrast values. Compare nearest-even pooled valid means, then 5-bit means alone, interval and scaled. Map [1,255] onto [0,31] by nearest-even rounding, recover linearly. Use existing Lab support flags. Missing faces do not contribute. With both faces available round the absolute half-difference to nearest of 0,1,2,4,8,16,32,64 (lower tie), otherwise zero.

Use log1p distances and the supplement mean, median and upper quartile. Interval compares to the closest point in the clipped decoded range for both heads. Scaled (primary) compares to center in the primary head and divides absolute error by one plus decoded spread before log in the secondary. Report changes against 5-bit means by winning record mean decoded spread >=2, saturation, first and rolling metrics, exact hindsight limits separately. Same two-fold 387-product development set, +/-90, >=85% correct accepted and both errors <1%, 64 bytes. No independent test.

## Findings

[Counts](contrast-bank.csv), [gates and bounds](contrast-bank-audit.csv), [paired changes](contrast-bank-paired.csv). Full reproduced all 64 rows. Of 6192 band instances across starts, 66 exceeded the half-difference range.

|Method|First correct /1408|First unknown /1688|Rolling correct /68112|Unknown folds /46632 and /45040|Pairs /3447136|Wrong known|Hindsight correct|
|---|---:|---:|---:|---:|---:|---:|---:|
|Full|1084|11|51139|367 + 426|4290|31|52404|
|Pad|1086|11|51124|406 + 428|4466|31|52264|
|Mean8|1120|23|52086|608 + 565|7084|28|51526|
|Mean5|1114|26|51948|614 + 704|6710|45|51303|
|Interval|1068|24|49745|749 + 314|3234|53|53391|
|Scaled|1058|11|49573|371 + 419|6710|14|51904|

Scaled dropped 1566 hits vs full, including 1311 on pillows. Against mean5, interval recovered 1513 high-spread hits but lost 1938 there and added 71 unfamiliar accepts while preventing 129. Scaled prevented 85 high-spread unfamiliar accepts and gained 53 hits there but lost 793. Hindsight selects both cutoffs per fold using evaluation labels. Even interval remains below 57896. Keep full. Shifts repeat probes.
