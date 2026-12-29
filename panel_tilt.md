# Giving more training weight to difficult groups

Two reviewers checked four development arms. [Li et al.](https://arxiv.org/abs/2007.01162) describe exponential tilting of losses. [Sagawa et al.](https://arxiv.org/abs/1911.08731) highlight regularization for worst-group generalization. This application uses a smooth training objective without any population guarantee.

Reproduce the [raw category exclusion protocol](gallery_center.md), including the 64-byte pooled record and calibration gates. Compare both existing [within-panel losses](lookalikes.md), ordinary and smooth, with and without a panel tilt. Each panel contributes half mean positive softplus plus half mean negative term over 80 training probes. Negatives use either mean softplus over 39 nonmates or softplus of their log-mean-exp score. Aggregate by arithmetic mean or 0.05 times log-mean-exp of panel losses divided by 0.05. Add the original L2 penalty once outside the aggregate. No independent sample access.

Check analytic gradients, convergence, uniform fits against the existing solver and raw control counts. Report weights including combined chair mass, first and repeated counts, category minima and error maxima. Repeated chair panels can dominate, and mislabeled lookalikes could attract weight. A lower training loss on the worst group may not reduce tail errors on an omitted category.

## Results

[Counts and thresholds](panel-tilt.csv) and [fits](panel-tilt-fit.csv). All fits converged. Maximum gradient check error below 2e-10, final gradient below 4e-8, uniform coefficient difference below 1.2e-9. Uniform scoring used the original solver after this check. Control counts reproduced. No ties or wrong known accepts.

| Loss | First correct /264 | First unfamiliar /240 | First false pairs /10824 | Rolling correct /11088 | Rolling unfamiliar /10080 | Rolling false pairs /454608 |
|---|---:|---:|---:|---:|---:|---:|
| Within |230|0|57|9547|38|2398|
| Smooth |239|0|66|9918|35|2728|
| Tilt within |231|1|62|9565|54|2530|
| Tilt smooth |240|0|63|9879|35|2618|

For included chairs, the three panels received 60% uniformly, 51.65 to 54.05% under tilted within, and 43.58 to 48.56% under tilted smooth. Only tilted smooth ranked all 11088 known queries correctly, but its gates still rejected 1209. Smooth alone gave the highest rolling recognition, up 371 accepted hits over within at the cost of 330 more false pairs. Its 35 unfamiliar accepts involved four objects.

Sofas were the weakest category for recognition and pair errors throughout. For the four rows in order, sofa hits were 1450, 1535, 1454 and 1504 of 1848. False pairs were 1232, 1056, 1320 and 946 of 75768. No method met both sofa targets. The highest category unfamiliar rate in each row was on tables with 15, 13, 15 and 13 accepts of 1680 respectively. Smooth improved table hits to 1614 of 1848. This is development only. Each held category uses a different model, and gallery shifts reuse probes.
