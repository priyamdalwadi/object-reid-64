# Averaging features versus keeping opposing views

[Su et al.](https://openaccess.thecvf.com/content_iccv_2015/papers/Su_Multi-View_Convolutional_Neural_ICCV_2015_paper.pdf) studied multi-view pooling for shape recognition. [Hou et al.](https://openaccess.thecvf.com/content/CVPR2024/papers/Hou_Learning_to_Select_Views_for_Efficient_Multi-View_Understanding_CVPR_2024_paper.pdf) investigated resolving ambiguity with additional views. Here both views are fixed. Two reviewers checked this development comparison. Include the suggested mean-only ablations.

Follow the [category-disjoint raw protocol](gallery_center.md) and verify pooled control parity. Keep the pooled 16-byte Lab field and 13 Lab features. Replace the 48 neural bytes with two 16-byte DINO and two 8-byte SigLIP fields for front and back. Use either the same first half of each full projection twice or complementary halves in front/back order. Normalize centered features and each query projection half to unit length. Compare with signs divided by square root of half width. Fit within-category logistic models as before on means of each branch's two scores with or without both absolute differences. Refit thresholds per fold and arm. No gallery correction.

Report direction, rank, false pairs, unfamiliar accepts, ties, gap means for matching and nonmatching comparisons, and sensitivity of features to reversing enrollment order. Complementary gaps mix projection noise with view changes. Splitting can dilute useful common evidence. Evaluate all five variants only on the original development panels. The independent validation studies remain closed.

## Results

[Full counts](split-views.csv). The pooled control reproduced all shared counts and cutoffs. Every arm ranked 264/264 first and 11071/11088 rolling known probes correctly, without ties or wrong known accepts. The acceptance decisions differed.

| Encoding | First hits /264 | First unfamiliar /240 | First false pairs /10824 | Rolling hits /11088 | Rolling unfamiliar /10080 | Rolling false pairs /454608 |
|---|---:|---:|---:|---:|---:|---:|
| Pooled |230|0|57|9547|38|2398|
| Shared |215|0|56|8829|25|2266|
| Shared with gaps |202|0|73|8480|30|3124|
| Complementary |221|0|63|9225|20|2552|
| Complementary with gaps |213|0|62|8873|24|2728|

Keep pooling. Complementary means alone improved table hits from 1558 to 1596, but reduced sofa hits from 1450 to 1266. Adding gaps hurt overall in both designs. Swapping enrollment order left shared features unchanged and changed complementary mean scores by 0.0423 on average in absolute terms. Shared DINO gaps averaged 0.1190 for mates versus 0.0913 for others, while SigLIP gaps averaged 0.0668 versus 0.0794. Complementary gaps were 0.1306 versus 0.1235 and 0.0834 versus 0.1372 respectively. These summaries use all evaluation panel pairs before cyclic sampling. The diagnostic columns repeat these panel summaries in both scopes.

The largest remaining opportunity here is distinguishing a true top match from an unfamiliar lookalike without rejecting so many correct leaders. These repeated development trials do not establish independent transfer.
