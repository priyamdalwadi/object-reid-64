# Where does the correct object lose visual evidence?

Both agents reviewed. [PVEN](https://openaccess.thecvf.com/content_CVPR_2020/papers/Meng_Parsing-Based_View-Aware_Embedding_Network_for_Vehicle_Re-Identification_CVPR_2020_paper.pdf) motivates checking shared visibility. This is a descriptive audit of the [eight frozen category exclusions](category_drop.md). Reproduce all original first and rolling counts across four categories before interpreting any strata. No new scoring rule or holdout.

Group rolling exposures separately by thin probe and thin mate (width/height below 0.5, using decoded mean log2 aspect for the opposing template), probe mean edge code below 16 across valid bands, and nearest nonmate in the current gallery within 5 units of probe color. Use Euclidean distance of common-band mean OpenCV Lab codes. Keep missing values separate. These proxies cannot establish surface visibility or cause. Count distinct start/side probe slots and repeated exposures, splitting known failures into rank, raw then confidence.

For each absent search compare the best raw rival to the counterfactual true record using DINO and SigLIP cosine, mean Lab distance, mean absolute edge error on shared bands and absolute log aspect error. Report wins, ties within 1e-10 and unavailable comparisons, shared bands, both overall and on accepted unfamiliar searches. True template access in these diagnostics is never allowed in deployment. Overlapping strata are not additive. Repeated probes do not imply independent trials.

## Development findings

All eight fits reproduced the archived first and rolling counts. Pillows had 1,697 ranking failures, 6,620 further raw rejections and 183 further confidence rejections among 21,296 known exposures. When only the enrolled record was thin, just 22/3,212 succeeded (one of 146 probe slots ever succeeded). In the reverse direction 792/3,234 succeeded. The two non-thin views gave 11,982/14,850 correct but 1,923 of the 1,937 unfamiliar accepts. Close color rivals also increased unfamiliar acceptance from 995/29,869 to 942/7,403.

Against the selected rival on 5,622 absent searches with thin true enrollment and non-thin query, SigLIP preferred the missing mate 77.5% of the time, DINO 40.8% and aspect 20.1% (half ties). This suggests testing a separate match rule for that geometry. This comparison does not measure search accuracy. The true mate is unavailable in an absent search. A separate problem remains with excessive confidence on broad views. See [counts](view-cues.csv) and [cue comparisons](view-cues-comparison.csv).
