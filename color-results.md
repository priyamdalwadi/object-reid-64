# Lightness diagnostic results

The live encoder keeps DINO and SigLIP RGB features. Its separate color term stores Lab a/b, omitting L. Neutral grays share a/b coordinates, so this histogram can contribute a perfect 0.25. Other bounds track saturation and position. Camera logs retain totals only, so we cannot apportion controller errors.

With 24 development objects at three gains, false accepts for synthetic dark/white twins were 72/72 original, 38/72 HSV, 72/72 reduced chroma alone and 8/72 with lightness. Corresponding genuine neutral hits were 72, 69, 72 and 71. RGB hits fell from 66/72 to 64/72 with lightness. Both accepted 0/72 real unknowns and 0/72 synthetic hue swaps. Trials are correlated with supplied masks. They do not validate a detector, controller, or population error rate.

Run from live assets with python PATH/color_probe.py ALOI_FOLDER and python PATH/color_report.py. Supply aloi_mask4.tar and aloi_red4_view.tar. See color-plan.md. decision_max reflects any veto. No webcam data included.
