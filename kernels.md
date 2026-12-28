# Comparing identical compressed color histograms

Both reviewers approved ten development comparisons inspired by [Vedaldi and Zisserman](https://www.robots.ox.ac.uk/~vgg/publications/2011/Vedaldi11/vedaldi11.pdf). Use [setup24 and expanded48](binning.md) once each with identical per-fold palettes and enrollment digits across five rules. No independent gallery access.

Let p be the squared unit-normalized decoded digits and q the continuous query frequencies. Compare B = sum sqrt(p q), 1 - sqrt(1 - B), 1 - log(1 + 20(1 - B))/log(21), sum min(p,q), and sum 2pq/(p+q). Zero denominators contribute zero. Clip B into [0,1] for transforms. Empty histograms give zero similarity. Unchanged invalid policy. The first three rank color alone identically but change the contribution to fusion. Near-equal vectors may amplify quantization jitter. Intersection and chi-square may penalize erased colors.

Apply the same rule to fitting, setup, reference, calibration and evaluation comparisons. Refit ID30, two-way offsets and first-gallery 24 and half-gap gates for each. Verify both controls and unchanged encoding. Report paired changes, ties, errors and first and rolling panels. Development only.
