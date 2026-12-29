# Reference-assisted sign encoding

[Exemplar SVM encoders](https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Zepeda_Exemplar_SVMs_as_2015_CVPR_paper.pdf) use negative examples to emphasize distinctive features. Test a single analytic update before packing the dual_gate record. Both reviewers approved. Expect modest subtraction to help but strong subtraction to remove stable detail.

Use each fold's opposite development half only, four cardinal views per product. It already supplies metric training and is disjoint from all scored training, calibration and evaluation families. Freeze this bank before encoding. Pool original centered unit front and back features as in turn.pack, project and L2 normalize the pooled direction in each retained branch. Compare original normalized sign vectors against projected unit bank rows. Subtract lambda times the unnormalized weighted mean bank direction using softmax cosine / .05. Repack signs. Test zero, .25 (primary), .5 and 1. Preserve original ties at zero. Verify face reversal, byte parity at zero and unchanged Lab, difference and query inputs.

Refit both heads and both cutoffs exactly as dual_gate for each variant. Same rolling and first galleries, four starts, paired opposite enrollment and individual +/-90 queries. Report effective bank size, flips, minimum residual norm, enrollment overhead and both false match rates. Same targets >=85%, <1% each and 64 bytes per enrolled object. Bank is additional shared enrollment memory. No independent claims.

## Outcome

Byte parity at zero, control counts and both cutoffs, order invariance, and non-neural columns passed. No wrong known accepts. [Counts](bit-margin.csv) and [encoding checks](bit-margin-bank.csv).

|Lambda|First correct /1408|First unfamiliar /1688|First raw /66704|Rolling rank /68112|Rolling correct /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|
|---|---:|---:|---:|---:|---:|---:|---:|
|0|1027|19|415|66857|48359|518 + 360|17908|
|.25|1005|16|368|66959|47629|412 + 372|15928|
|.5|1023|13|289|66943|48361|325 + 439|13090|
|1|626|1|39|65631|29894|50 + 83|2288|

The primary .25 improved rank but lost 730 hits. The exploratory .5 gained only two hits, lost four first-gallery hits and reduced pooled unfamiliar accepts by 114. Fold 1 worsened by 79. Both rolling folds were below 1% unfamiliar, but stools had 155/6168 and planters 130/10168. Planters also had 5214/508288 false pairs. Pillows remained at 9280/21296 correct. No general success or independent test.

At .5 about 10% of neural bits changed. Effective neighbors by inverse squared weight sum averaged 27.5-29.3 images on DINO and 19.3-20.1 on SigLIP. Minimum residual norm exceeded .51. The shared float64 bank costs 1966080 or 1996800 bytes. Beyond projection, one update needs two passes of 320 times bank rows, 491520 or 499200 multiply-accumulates plus two softmaxes per enrollment. The audit repeats this in reverse. Matching uses no bank. No hardware timing claim.
