# Lightness diagnostic, locked before execution

Two reviewers flagged exposure sensitivity, mask leakage and threshold confounding. Predict fewer neutral swap accepts, possible exposure rejects and little protection against equal-brightness swaps. No prior camera frames retained.

First 24 review-41 ALOI IDs paired consecutively. Supplied masks and live DINO/SigLIP and banks, no detector. Enroll 0,20,50,70 and query 160. Original vs existing HSV alternative vs Lab a/b compressed from six to four bits per bin with zero padding vs compressed Lab plus min/max across views of masked gray p50 and p85. Retain both old bounds. Subtract mean distance outside those intervals divided by 255, ignoring first 25 levels per statistic. Existing threshold. Reject if winning candidate fails, no runner-up. Check 64 bytes each.

Original RGB plus synthetic shell values using s = gray/255. White 165+55s, dark 25+30s, two near-equal-luma BGR hues (45,75,175) and (175,100,76) scaled by .7+.3s. Alternate shades across pairs, both members same palette. Test 1, 0.65 and 1.15 gains, synthetic unknown opposite palette at each gain. Exact repeat at 0 as positive control. Next pair IDs as real unknowns. Round and clip, count failures. No tuning or real-world claims. Views and gains are correlated.
