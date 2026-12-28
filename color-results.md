# Lightness diagnostic results

The live encoder keeps DINO and SigLIP RGB features. Its separate color term stores Lab a/b, omitting L. Neutral grays share a/b coordinates, so this histogram can contribute a perfect 0.25. Other bounds track saturation and position. Camera logs retain totals only, so we cannot apportion controller errors.

With 24 development objects at three gains, false accepts for synthetic dark/white twins were 72/72 original, 38/72 HSV, 72/72 reduced chroma alone and 8/72 with lightness. Corresponding genuine neutral hits were 72, 69, 72 and 71. RGB hits fell from 66/72 to 64/72 with lightness. Both accepted 0/72 real unknowns and 0/72 synthetic hue swaps. Trials are correlated with supplied masks. They do not validate a detector, controller, or population error rate.

Run from live assets with python PATH/color_probe.py ALOI_FOLDER and python PATH/color_report.py. Supply aloi_mask4.tar and aloi_red4_view.tar. See color-plan.md. decision_max reflects any veto. No webcam data included.

## Follow-up with a conservative brightness check

Run the same commands with --second appended to both. The remaining 36 development objects in review-41 give 108 correlated trials per condition across three exposure gains. See guard-summary.csv and guard-trials.csv. Known hits require the right ID. False accepts below refer only to unknown queries.

| Condition | Original hits | Guard hits | Original false accepts | Guard false accepts |
|---|---:|---:|---:|---:|
| Real RGB and exposure variants |104|104|0|0|
| Artificial dark vs white |105|105|108|0|
| Artificial 40% dark core |103|103|106|0|
| Artificial hue swaps |105|105|0|0|

No invalid trials. The compressed-only control matched original counts. The continuous penalty lost two real RGB hits and still accepted 12 neutral swaps and 8 mixed swaps. The guard preserved the original wrong-ID errors, including five for known mixed shells. The synthetic brightness gaps are deliberately large. A 40% dark core leaves a majority shell, favoring the median check. These tests do not establish a sub-1% rate, performance on real controllers or rejection of same-color twins. Ground-truth masks avoid detector errors. Camera white balance, glare, box background and exposure can defeat this check.

Images and masks come from the Amsterdam Library of Object Images (ALOI), Jan-Mark Geusebroek, Gertjan J. Burghouts and Arnold W. M. Smeulders. Only derived numerical results are included.
