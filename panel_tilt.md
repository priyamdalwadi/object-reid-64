# Giving more training weight to difficult groups

Two reviewers checked four development arms. [Li et al.](https://arxiv.org/abs/2007.01162) describe exponential tilting of losses. [Sagawa et al.](https://arxiv.org/abs/1911.08731) highlight regularization for worst-group generalization. This application uses a smooth training objective without any population guarantee.

Reproduce the [raw category exclusion protocol](gallery_center.md), including the 64-byte pooled record and calibration gates. Compare both existing [within-panel losses](lookalikes.md), ordinary and smooth, with and without a panel tilt. Each panel contributes half mean positive softplus plus half mean negative term over 80 training probes. Negatives use either mean softplus over 39 nonmates or softplus of their log-mean-exp score. Aggregate by arithmetic mean or 0.05 times log-mean-exp of panel losses divided by 0.05. Add the original L2 penalty once outside the aggregate. No independent sample access.

Check analytic gradients, convergence, uniform fits against the existing solver and raw control counts. Report weights including combined chair mass, first and repeated counts, category minima and error maxima. Repeated chair panels can dominate, and mislabeled lookalikes could attract weight. A lower training loss on the worst group may not reduce tail errors on an omitted category.
