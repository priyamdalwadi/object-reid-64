# More viewpoints for training the 64-byte matcher

Two reviewers cleared the four development arms below. Motivated by [viewpoint-aware recognition](https://openaccess.thecvf.com/content_CVPR_2020/papers/Liu_Recognizing_Objects_From_Any_View_With_Object_and_Viewer-Centered_Representations_CVPR_2020_paper.pdf) and [hard batch mining](https://arxiv.org/abs/2112.04761). This adapts training of the logistic comparison layer only. The frozen image encoders, short [record](stripes.md), setup IDs, original-angle calibration and evaluation stay fixed.

1. Repeat short with the first 22 fitting IDs enrolled.
2. Train on the complete 128 fitting IDs at the original angles. Give genuine and wrong pairs half the mass each, balanced over usable identities and directions. Skip fit queries missing their true pair.
3. Average three such fitting sets equally, starting at 0, 30 and 60 degrees. Each set enrolls the starting view and its opposite, testing both quarter turns separately. Only compare within each set.
4. Refit once using arm 3 scores within fitting sets. Split negative mass equally between all eligible wrong IDs and the five highest scoring wrong IDs per query, ties in gallery order.

Retain total logistic weight 24. Use the same 12 original setup IDs and features per fold. Fit gates separately on the first calibration gallery as in stripes. Report first and all overlapping shifts with both unfamiliar directions and failed inputs included. Expect better coverage of viewpoint variation. Mining can overweight twins and increase genuine rejection. No new identities or independent testing. Only development IDs are decoded.

## Development results

Run native_image.run(30) and native_image.run(60) from [native_image.py](native_image.py) in addition to the original cache, then [angle_fit.py](angle_fit.py). [Counts by panel and direction](angle-fit.csv). The short control reproduced every prior count. Each new start had four unusable views out of 1680 before splitting. Extra views enter fitting only.

| Training | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---:|---:|---:|---:|---:|
| Short |96|5|12732|914|5654|
| Full |99|4|13175|752|6028|
| Multi |101|6|13251|913|5632|
| Hard |100|7|13259|984|5170|

Full gained 443 hits over short and reduced unfamiliar accepts by 162. More angles added 76 hits at the cost of 161 additional unfamiliar accepts. Hard mining added eight further hits and 71 unfamiliar accepts. Hard reached 71.75% correct, 0.993% unfamiliar and 0.201% pair errors. Its negative direction alone had 523/49560 unfamiliar accepts. Panel zero exceeded 1% unfamiliar for every arm (338 to 443 of 33040). The full arm offers more pooled safety margin. None meet the recognition target.

## Follow-up protocol for vertical shape

Two agents approved this development comparison. [Silhouette width profiles](https://www.cse.msu.edu/~rossarun/pubs/DeCannGaitSWIR_SPIE2013.pdf) motivate recording how occupied width varies with height. Reproduce full, then use its 12 zero bytes at offsets 44 through 55. Compare Y12, W12, Y6, W6 and Y6+W6. Y is the linear quantile of foreground pixel center y divided by 144 at probabilities (i+0.5)/K. W averages foreground pixel counts per row divided by the maximum row count, in K equal height bands within the mask box, assigning by row center. Missing bands or empty masks give zero. Preserve all validity rules and original geometry. Normalize per view, average opposing enrollment views, round to nearest byte at scale 255, round each query separately. Append log1p of mean and maximum absolute differences for each group (four added terms for mixed, two otherwise). Refit as full. Report both scopes, coverage and errors. Y depends on camera placement and may duplicate existing height cues. W may change with perspective. No additional views or independent validation.

### Vertical shape results

[Runner](vertical.py) and [counts](vertical.csv). Reproduced every full control count. All modes retained 198 unavailable known comparisons out of 18480, with the same seven unusable images of 1680. No extra eligibility filters. Records were serialized and decoded at exactly 64 bytes.

| Features | First correct /132 | First unfamiliar /708 | Correct /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---:|---:|---:|---:|---:|
| Full |99|4|13175|752|6028|
| Y12 |102|6|13381|994|6490|
| W12 |100|5|13199|813|5764|
| Y6 |100|6|13240|1038|6270|
| W6 |99|4|13191|781|5874|
| Mixed |98|6|13197|1057|6204|

Y12 added 206 correct acceptances but exceeded the unfamiliar allowance by three. Absolute row measurements move with vertical translation of the object in the frame. The width features are relative to the mask, although the underlying full record still encodes position. W12 gained 24 hits while adding 61 unfamiliar accepts. No variant beat hard mining on pooled recognition while satisfying both pooled error budgets. These comparisons reuse the same development objects.
