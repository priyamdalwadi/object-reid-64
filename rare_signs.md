# Do unusual fingerprint bits help reject lookalikes?

[Sivic and Zisserman](https://www.robots.ox.ac.uk/~vgg/publications/2006/Sivic06c/sivic06c.pdf) weighted visual words by document frequency. Here use the sign at a particular bit position as a token. Both reviewers approved this development test. A distinctive sign might separate similar objects but be unstable across views.

Repeat all eight [excluded fusion](excluded_fusion.md) fits with the same frozen raw gates (0.1% calibration allowance), winners and spin-balanced cross-category logistic training. Compare original 8 inputs, 12 adding DINO and SigLIP cosine and respective leads over their strongest alternative, 16 adding those four measures weighted by rarity. For each candidate, multiply each sign by -log((1 + number of matching signs among 21 others)/23), then normalize the resulting vector. Queries stay unit length. Check uniform parity, self exclusion and raw decisions. No future query or extra stored state. Split incremental changes versus 12 by category and gallery median nearest cosine on 312 signs, using median calibration density per fit as boundary (high includes equality). Report [hindsight limits](excluded_odds.md) separately.

Require at least 85% correct accepted and both raw pair and absent accept rates below 1% on first and rolling galleries at catalog +/-90 from two opposing views, 64 bytes per record. No independent evaluation.

## Results

Run rare_signs.py from CameraLab after neighbor_cache. [Counts](rare-signs.csv), [gate checks](rare-signs-audit.csv), [density splits](rare-signs-density.csv), [hindsight](rare-signs-bounds.csv). Eight-field parity and raw mask equality passed.

Fields | First correct /1408 | First unfamiliar /1688 | Rolling correct /68112 | Rolling unfamiliar /91672 | Rolling wrong known
---|---:|---:|---:|---:|---:
8 | 1126 | 31 | 52874 | 1925 | 87
12 | 1101 | 27 | 51445 | 1612 | 31
16 | 1099 | 26 | 51095 | 1565 | 48

All arms passed 614/66704 and 31306/3447136 false pairs. Rarity added 268 correct and lost 618 versus 12 fields. It introduced 86 unfamiliar accepts and prevented 133. Planters accounted for a net 64 prevented, exceeding the overall benefit. Only 308 of 68112 known exposures were below the per-fit calibration density median. This limits the density comparison. The hindsight rolling upper bound under the pooled unfamiliar cap was 50703 for 16 fields even ignoring pair constraints, below the 57896 required. Reject this change.
