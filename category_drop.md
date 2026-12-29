# Removing an entire product type from development training

[Domain generalization](https://arxiv.org/abs/2007.01434) motivates testing [mix0.25](margin_blend.md) with an unseen product category. Both reviewers approved. Reproduce both ordinary folds. For each omitted type, remove its 12 references and all opposite-half examples from the learned metric, bank, query offsets and two verifier stages. Refit on the same original sources, remaining three types and unchanged original calibration with grouped two-ID gates. Evaluate the omitted category and the preceding one in circular alphabetical order (LIGHT_FIXTURE, PILLOW, PLANTER, STOOL_SEATING). The latter is a control for number of types, with other products of the tested type still in training. Type composition and product counts vary. LAMP is related to LIGHT_FIXTURE, so this tests catalog type exclusion and not semantic independence.

Check train and calibration metadata, family isolation, sizes and mass 126 per source for regressions and residual fits, first and rolling ranks, raw eligibility and paired changes by angle. No tuning. Same 387 development products, first and rolling 22-entry galleries, catalog +/-90, >=85% correct accepted and both errors <1%, 64 bytes. No access to prior independent images or scores.

## Results

Run category_drop.py from CameraLab. The full control reproduced both folds. An initial bank-size assertion caught a missing exclusion before evaluation. The corrected runs use 36 references and 524-644 bank views for exclusions. See category-drop-audit.csv and category-drop.csv for sizes and paired comparisons.

Rolling searches | Accepted correct / 68112 | Unknown accepted / 91672 | False pairs / 3447136 | Wrong known
---|---:|---:|---:|---:
Full | 58179 | 902 | 2838 | 63
Other type removed | 56842 | 970 | 2354 | 95
Tested type removed | 56141 | 2987 | 7876 | 145

Excluding the tested type gave 82.42% recognition, 3.26% unfamiliar accepts and 0.228% false pairs. First galleries also failed (1175/1408, 48/1688 and 181/66704). Pillow unfamiliar accepts rose from 454 to 1937. The correct ID led 66254 times but only 56389 cleared the raw threshold. Even perfect final confidence decisions at these raw scores and gates would cap recognition at 82.79%. This points to recalibrating raw scores across types. These repeated searches are development evidence.
