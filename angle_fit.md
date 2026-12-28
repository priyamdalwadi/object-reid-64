# More viewpoints for training the 64-byte matcher

Two reviewers cleared the four development arms below. Motivated by [viewpoint-aware recognition](https://openaccess.thecvf.com/content_CVPR_2020/papers/Liu_Recognizing_Objects_From_Any_View_With_Object_and_Viewer-Centered_Representations_CVPR_2020_paper.pdf) and [hard batch mining](https://arxiv.org/abs/2112.04761). This adapts training of the logistic comparison layer only. The frozen image encoders, short [record](stripes.md), setup IDs, original-angle calibration and evaluation stay fixed.

1. Repeat short with the first 22 fitting IDs enrolled.
2. Train on the complete 128 fitting IDs at the original angles. Give genuine and wrong pairs half the mass each, balanced over usable identities and directions. Skip fit queries missing their true pair.
3. Average three such fitting sets equally, starting at 0, 30 and 60 degrees. Each set enrolls the starting view and its opposite, testing both quarter turns separately. Only compare within each set.
4. Refit once using arm 3 scores within fitting sets. Split negative mass equally between all eligible wrong IDs and the five highest scoring wrong IDs per query, ties in gallery order.

Retain total logistic weight 24. Use the same 12 original setup IDs and features per fold. Fit gates separately on the first calibration gallery as in stripes. Report first and all overlapping shifts with both unfamiliar directions and failed inputs included. Expect better coverage of viewpoint variation. Mining can overweight twins and increase genuine rejection. No new identities or independent testing. Only development IDs are decoded.
