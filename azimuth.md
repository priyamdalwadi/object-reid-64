# Does a quarter turn depend on the starting angle?

Two reviewers approved one paired development study. Freeze the [fixed smooth model](fixed_transfer.md), means, scaler and gates. Use the same 387 extra evaluation spins, with 22 enrolled per gallery. Each trial stores 64 bytes from opposite images. Starting at spin indices 0, 18, 9 and 27, take frames at offsets 0, 18, 36 and 54 modulo 72. Enroll first and third, query second and fourth independently. [ABO source and credit](abo.md). Frame-derived angles are relative to the catalog start. No physical camera metrology or assumption of a consistent semantic front.

Verify hashes, dimensions, roles and start-zero parity before scoring alternatives. Log duplicate views, stop for cross-ID exact collisions, retry missing downloads and leave affected oblique panels incomplete if missing. No dropping, substitution or changing thresholds. Report first and all cyclic shifts, direction, per-object changes and failure recurrence. Starting orientations share IDs and reverse roles of the same photos. Keep the original orientation mandatory. No selection among starts or claims of fresh independent validation. Edge-on surfaces may be less visible at the original orientation.

The [official catalog](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) specifies 72 views per spin in five-degree steps. Run azimuth_fetch.py from CameraLab/abo, then azimuth.py from CameraLab. Use the exact smooth weights from lookalikes-fit.csv and both recorded cutoffs in fixed-transfer.csv. Verify original counts before reading the extra views. Keep all public source images local.

## Results

[Counts and directions](azimuth.csv), [object outcomes](azimuth-ids.csv), [image audit](azimuth-images.csv). Original counts reproduced. All 1548 new frames were retrieved, no repeat hashes or crop fallbacks. Across 3096 images widths ranged from 143 to 1734 and heights from 201 to 1541. Only public catalog identifiers and measurements are included.

| Start | First hits /176 | First unfamiliar /598 | First pairs /16852 | Rolling hits /17028 | Rolling unfamiliar /62858 | Rolling pairs /1740464 |
|---|---:|---:|---:|---:|---:|---:|
| 0 |114|5|65|9593|596|8514|
| 45 |130|2|109|11089|482|11616|
| 90 |113|8|69|9636|583|8580|
| 135 |125|5|130|10705|441|11396|

No start passed overall. Relative to 0, the 45 start gained 1496 rolling hits, including 1566 gained on fixtures alone. Fixtures passed the rolling point checks at both diagonal starts. Planters still exceeded both error limits at every start despite crossing 90 percent recognition at both diagonals. Stools also exceeded both limits throughout. The weakest rolling recognition starts were 0 for fixtures and planters, and 135 for pillows and stools. Reversing the original roles yielded 4476 versus 5160 hits by direction and reduced rank hits from 16719 to 15740.

Each spin has 44 enrolled trials per start. Compared to zero, 84 improved and 59 declined at 45, 40 improved and 33 declined at 90, and 82 improved and 64 declined at 135. Of 387 spins, 130 had fewer than 38 correct at every start. Seventy-three had no correct acceptance at any start, comprising 67 pillows, four fixtures and two planters. Sixteen unfamiliar spins caused false accepts at every start, 48 at least once. These exposures are correlated. Starting angle matters, but merely changing it cannot explain the persistent failures.
