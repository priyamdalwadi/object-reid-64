# Retrospective calibration control after round 44

Both panels already scored. 115/2880 direct crossings and 2.11% / 3.03% unfamiliar acceptance at 20 motivate a calibration-only change. Two pre-execution reviews support testing four frozen rules with no test selection. No payload or encoder changes.

Use original 40 calibration IDs. First lock the ten disjoint greedy CLIP pairs from r0 across those 40. For gallery size k of 2, 12 or 20, compare original T, size-adjusted S(k) via the original boundary with rate 0.005 × 2/k, pair-adjusted max(T,P), and joint max(S(k),P). S(k) takes the next float64 above the largest 238th, 40th or 24th highest unfamiliar score across the 120 calibration cells. Verify S(2)=T. P is the next float64 above the eighth largest direct wrong score across the 1440 directed calibration comparisons at 160 degrees, including trials where the correct score wins.

Replay nested galleries and pair tests for each threshold on both previously scored panels, reporting ordinary two-candidate checks as well. Pairs always have two candidates even when applying a larger-gallery cutoff. Stricter thresholds should reduce errors and may drive the weakest group below 85%. The heuristic cannot guarantee error control with correlated gallery scores or unmatched distractors. Report duplicates, all failures and no fresh validation claim.
