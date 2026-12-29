# Comparing a side photo with separate front and back surfaces

The first pillow in the [ABO](abo.md) development manifest (c61d60ae) has woven rows on the front and a plainer back. The side photo shows both. [Part alignment](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhong_Robust_Partial_Matching_for_Person_Search_in_the_Wild_CVPR_2020_paper.pdf) motivates testing partial matches. This is a hand-designed approximation. Two agents reviewed the study. No claim that all products have a visible seam.

Repeat [fixed smooth transfer](fixed_transfer.md), keeping 48 neural bytes and the original crop, foreground mask, Lab and edge scales. Compare original four-band pooled profile, two-band pooled profile repeated twice, separate two-band front and back profiles with query split at center, and the same with three candidate cuts. Two bands means top and bottom halves of the object bounding rectangle. Require eight eroded foreground pixels per band, otherwise mark missing. Divide the query width at nearest integer to one half, one third or two thirds. For each cut compare both left-right assignments to the two faces. Require at least one matched band per face. If all fail, compare each enrolled face to the same whole-width two-band query and report fallback. Stop if no bands match at all.

Choose one assignment per pair minimizing mean log(1 + absolute code difference) over matched bands and four channels plus log(256) times fraction missing. Prefer greater coverage then center, third, two thirds, direct before swapped within each cut. Use all original comparison statistics from that one assignment. Apply everywhere including training and recalibrate. Report coverage, selection among mates and nonmates, both errors, and [hindsight bounds](gate_limit.md). More choices may inflate false matches, and sides may be foreshortened or highly asymmetric. Reuse only the development data including the inspected example.

## Results

[Calibrated and diagnostic counts](seam.csv) and [assignment coverage](seam-choices.csv). All 4476 original profiles reproduced. The original decisions and bounds matched and neural fields were unchanged. Batches are training (0), calibration (1-6), original evaluation (7-12), then fixtures, pillows, planters and stools (13-16). Choices 0-5 are direct then swapped for each cut in protocol order.

| Profile | Original hits /11088 | Original unfamiliar /10080 | Original false pairs /454608 | Extra hits /17028 | Extra unfamiliar /62858 | Extra false pairs /1740464 |
|---|---:|---:|---:|---:|---:|---:|
| Original |9218|13|1452|9593|596|8514|
| Two bands pooled |9256|0|1628|9888|597|9196|
| Center split |8725|15|1166|9247|570|7766|
| Three splits |9272|30|1342|10000|672|8074|

Extra evaluation had zero whole-query fallbacks. Testing three cuts reduced partially matched genuine profiles from 50 to 15 of 774, and partially matched nonmates from 6006 to 1805 of 79112. The center won for 329 genuine and 23385 nonmate pairs. Flexible splits improved pillow hits from 1118 to 1401 of 5324 while raising unfamiliar accepts from 73 to 134. Pillow partial coverage fell from 44 to 10 of 242 genuine pairs. No extra category passed its separate diagnostic ceiling.

The flexible split also exceeded the pooled unfamiliar budget on the extra first galleries (6/598) and rolling galleries (672/62858). Pooled two bands gained 295 extra rolling hits versus original at the cost of 682 extra false pairs. It still missed recognition by a wide margin and had 220/6030 unfamiliar accepts on stools. Keep these observations exploratory. This experiment cannot establish that visible surface boundaries correspond to estimated splits.
