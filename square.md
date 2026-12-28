# Testing how much of the image the encoders see

[Aspect ratio and dynamic feature fusion for vehicle re-identification](https://www.techscience.com/cmc/v87n2/66605/html) motivates examining the effect of cropping. The current [shape model](texture.md) fits the long dimension of each object to 420 pixels. A thin side view may have very few useful patch columns. Stretching can also erase informative proportions and introduce artifacts.

Two agents reviewed this development study. Use the ten existing ABO panels including setup views. Keep the quarter_extract.py foreground threshold, closing, component rule and full-frame fallback below 1.5% foreground. For square input resize the masked bounding box with OpenCV INTER_AREA to 420 by 420 and surround it by 14 pixels of white. Average pool the 448 canvas to 224 as before. Keep original quantile and shape measurements. Compare the original, square for DINO alone, square for SigLIP alone, square for both and normalized equal averages of original and square unit embeddings for each branch. Apply the same choice to every role. Recompute setup means, four-direction half-strength transforms, sign codes and opposing-view agreement. Preserve the 64-byte shape layout, original nested category folds and all shift tests. Check baseline count parity. Track encoder workload, fallback and aspect groups by original query foreground box longer side divided by shorter: below 1.5, 1.5 to below 3, and 3 or above. These strata never affect training or gates. No new validation objects.

[Run square_extract.py](square_extract.py) then [square_score.py](square_score.py) from CameraLab after the shape caches. [Panel counts](square-summary.csv), [shifts](square-shifts.csv), [strata](square-strata.csv). All 4668 image hashes were distinct. No crop fallback occurred. The extra square pass including image loading and both networks took 45.19 seconds after model loading on a local RTX 2080 Ti. Blending needs two passes per network. Every arm preserved all non-neural comparison terms exactly. The original reproduced all prior summary counts.

| Square input | First correct /440 | First unfamiliar /827 | Correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Thin correct /3586 | Thin unfamiliar /7826 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neither |352|9|35223|725|7649|2134|2|
| DINO |352|9|35177|780|7264|2141|2|
| SigLIP |342|10|34437|739|7964|2111|5|
| Both |346|10|34360|701|7963|2114|0|
| Blend |347|8|34581|749|8095|2117|0|

All alternatives lost pooled hits. With the original crop, recognition fell from 21410/25498 below aspect 1.5 to 2134/3586 at aspect 3 or greater, but very few unfamiliar probes were accepted in the latter group. Categories and aspect ratios are confounded.

## Query-only adjustment

Two agents reviewed a retrospective follow-up motivated by those inspected outcomes and [quality-aware scoring](https://arxiv.org/abs/2111.13475). Freeze the original crop, records and logits. Add alpha times log2(original foreground aspect / 1.5) clipped before multiplication to [0,2]. Alpha is 0, 0.25, 0.5 or 1. Invalid masks receive zero. Apply once to every candidate including all wrong comparisons. Refit both thresholds inside the same inner category folds. Verify original results at zero, unchanged rankings, ties and margins. Compare every panel and previous aspect stratum including lost hits and false accepts. No per-category selection. This can redistribute errors and cannot improve ordering for a fixed query.

[Run aspect.py](aspect.py) after the crop comparison. [Summary](aspect-summary.csv), [changes by group](aspect-strata.csv), [all shifts](aspect-shifts.csv). Zero reproduced all archived control summaries. Every fit preserved score ordering, ties and gaps within 1e-12.

| Alpha | First correct /440 | First unfamiliar /827 | Correct /46068 | Unfamiliar /89509 | Wrong pairs /2936626 | Thin correct /3586 | Thin unfamiliar /7826 | Thin false pairs /247478 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 |352|9|35223|725|7649|2134|2|410|
| 0.25 |353|10|35244|777|7654|2169|25|705|
| 0.5 |352|9|35183|780|7700|2202|35|1341|
| 1 |340|8|33822|790|7907|2262|107|2662|

Alpha 1 recovered 128 hits in the highest aspect group while losing a net 1529 in the other groups. Both error rates exceeded 1% for the thinnest group. At 0.25 only 21 additional pooled hits came with 52 more unfamiliar accepts. No setting is adopted. The side-view recognition problem remains unresolved.
