# Conditional verification

Following [directional matching](aspect_hinge.md) and both agent reviews, test a conservative fallback. The two scores have different scales. Freeze the original winner. If exactly one of its decoded aspect and the probe aspect is below -1 log2, replace the original gate decision with width 18 gates and require agreement of unique winners. Use each candidate's own mismatch for standalone raw pair errors. Check every accepted winner clears that pair gate. Replay the same training and verify refit calibration counts. Count mismatch support, boundaries within 0.05 of log threshold, disagreement and changes. Predict small recovery for thin enrolled views with limited effect on broad false accepts. Same eight development fits, first and rolling +/-90, 64 bytes, 85% and both errors below 1%.

## Results

Run thin_route.py from CameraLab. All 64 [rows](thin-route.csv) reconciled with the original paired counts. There were 814 of 42240 true calibration exposures routed by pair geometry per fit (repeated in each row). Of 29225 routed rolling searches, the models disagreed on 7051, none of which cleared the specialist gates. 6672 searches were near the boundary.

Pillows gained 130 correct decisions net but introduced 23 unfamiliar accepts. Stools lost 566 with no gains. Overall 541 gained and 1129 lost left 55553/68112 correct (81.56%), 3077/91672 unfamiliar accepts (3.36%, 90 added, zero prevented), and 8338/3447136 false pairs (0.24%). First galleries gave 1153/1408, 48/1688 and 194/66704. Reject this change. The original remains stronger. Directional shape alone offers no reliable basis for changing an acceptance rule across these product types.
