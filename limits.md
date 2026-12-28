# Threshold limits for role-specific scores

Two reviewers approved this ten-gallery development diagnostic before scoring. Freeze [role](roles.py) scores. Reproduce prior counts. Compare a raw floor alone, raw plus an independent threshold on the top score plus half the runner-up gap, and raw plus an independent gap threshold. Require a unique winner. No reassignment. Count singleton false matches against the raw floor alone.

Within each outer category fit thresholds jointly on inner held-category predictions. Maximize accepted correct hits under both strict 1% constraints, breaking ties by fewer unfamiliar accepts, fewer pair errors, higher raw cutoff then higher secondary cutoff. Use full precision, accept equal cutoffs, group ties and allow rejecting all. An optimal raw floor can always be raised to the lowest retained correct score. For each floor enumerate the weakest secondary cutoff for each allowable unfamiliar error count.

Separately, on pooled outer predictions compute the shared hindsight bound and a more generous category-specific bound by dynamic programming with the same two budgets pooled across categories. Keep all chair galleries together. Require 374/440 correct, no more than 8/827 unfamiliar and 274/27434 wrong pairs. These ceilings cannot be deployed and apply only to the stated rules. No validation data opened.
