# Can vertical silhouettes replace eight DINO bytes?

Two reviewers approved a development comparison. [Row width vectors](https://www.ee.iitm.ac.in/~raju/conf/c27.pdf#page=2) and our [earlier physical shape study](breadth.md) motivate describing an upright silhouette independently of bounding box position and horizontal scale. Outer span may help with stool legs and planter rims, but yaw, erosion and white objects can change the apparent outline.

Use original [smooth training and gates](cue_ablation.md) with 240 training and 240 calibration products at zero start. Report original 252 products and 387 extra products across four starts, all reused development examples. Retain the original 256 DINO signs as control. Compare the first 192 signs with zero padding and three replacements for the eight padding bytes. Normalize the query projection on the retained dimensions. Preserve all other 56 bytes including the 16 original appearance bytes.

Measure each row inside tight eroded foreground bounds. Divide occupied pixel count or inclusive outer span by box width, counting empty interior rows as zero. Integrate piecewise constant rows into 16 equal-height intervals, or eight each for combined occupancy then span. Stop on empty masks. Average opposing profiles before multiplying by 15 and rounding to nearest even. Store two digits per byte, first high. Compare continuous query on the same 0..15 scale with decoded profile. Append mean and nearest-even 75th percentile of log(1+absolute difference) across all 16 entries for each shape arm, including combined. Same smooth loss, 823 calibration pair budget, confidence above every unfamiliar winner, strict unique leaders.

Check original decisions, unchanged bytes, padding independence and digit round trips. Report first and rolling rank, eligibility, accepted correct, false pairs, unfamiliar errors and paired changes against padded by category and angle. Track extreme codes and narrow queries (eroded width less than half height). Retain targets of 85% recognition at +/-90 degrees and under 1% for each error. No independent validation.

## Results

[Run outline_code.py](outline_code.py) after band_grad from CameraLab. [Counts by group and start](outline-code.csv) include matched changes against padding. Original counts and thresholds reproduced. No empty eroded masks among 6024 inputs. Padding independence, retained bytes and nibble round trips passed. Across 36480 digits per arm (training, calibration and development including repeated orientations), zero/full counts were 2556/3468 occupancy, 1993/5183 span, 1880/3602 combined. Extreme values are valid shapes.

| Code | Original hits /11088 | Extra hits /68112 | Extra unfamiliar /251432 | Extra false pairs /6961856 | Narrow extra hits /12650 |
|---|---:|---:|---:|---:|---:|
| Original |9218|41023|2102|40106|6682|
| Padding |9236|40929|2084|40326|6656|
| Occupancy |9433|41893|2213|39754|6939|
| Span |9104|39307|1665|37334|6352|
| Both |9285|41080|2090|39270|6707|

Occupancy improved by 964 hits over padding and 870 over the original. Its original rolling errors were 13/10080 unfamiliar and 1518/454608 pairs. It passed the original first galleries (231/264, 0/240, 33/10824). On the extra panels only 54338 correct leaders passed the raw filter, below the required 57896. First galleries had 489/704 correct, 22/2392 unfamiliar and 374/67408 false pairs. The rolling pillow result was 4306/21296. Unfamiliar accepts on stools (1051/24120) and planters (877/33880) still exceed 1%. Repeated galleries are dependent. The additional features also change the fitted head. No independent validation warranted.
