# Can a fingerprint mark individual features as uncertain?

Both reviewers approved this development comparison. [Ternary hashing](https://doi.org/10.1049/ell2.12317) motivates a third state for ambiguous directions. Unlike [global agreement](uncertainty.md) and [fixed projection selection](select_bits.md), choose a separate mask for each object at enrollment.

Repeat [assisted full](kiss_metric.md) and a zero-padded binary prefix control using its first 160 DINO and 80 SigLIP directions. On these same directions project centered unit enrollment views separately. Compare retaining only agreeing signs (zero is positive) with keeping the same number of largest absolute mean projections per object and branch (stable lower index first), storing each selected mean sign. Five ternary digits per byte, least significant first, states -1/0/+1 mapped to 0/1/2. Require exact round trips, zero cosine if a whole branch is masked and unchanged Lab suffix. Cosine uses the full 160 or 80 dimensional continuous unit projected query against the decoded unit code. Also test adding both fractions of projected query energy on masked coordinates to the 15-feature head.

Refit smooth verifier and 823 calibration pair cap with confidence above every absent calibration winner per arm. No angle or category labels at inference. Report first and rolling decisions, retention by category and starting angle, and ranking. Verify full parity, equal counts and no side queries used in masking. Opposite sides can agree on details invisible at 90 degrees. The magnitude control may retain more useful directions. Require 85% correct accepted at +/-90 degrees, both unfamiliar and raw pair errors under 1%, 64 bytes per object. The 48 extra training references are the same as before. No independent validation.

## Development outcome

Every possible packed byte round-tripped, as did all observed records. Stored Lab fields matched. No empty branches. Across all roles the smallest retained counts were 105 DINO and 44 SigLIP. On extra development enrollments both policies retained 144.87/160 and 71.93/80 on average. The mean fraction of genuine probe energy in discarded dimensions was 2.23% and 2.46% for agreement versus 1.71% and 1.84% for magnitude.

|Policy|Original hits /11088|Extra hits /68112|Extra rank first|Extra absent /251432|Extra false pairs /6961856|
|---|---:|---:|---:|---:|---:|
|Full control|9291|39032|66046|1600|33286|
|Padded prefix|8894|37895|65574|1510|32406|
|Agreement|8954|37541|65751|1263|32032|
|Magnitude|8849|37019|65784|1141|30030|
|Agreement plus energy|9185|38903|65393|1565|27544|
|Magnitude plus energy|9424|39268|65848|1576|27082|

Magnitude plus energy gained 236 extra hits and reduced both errors versus the reproduced full control. It lost 198 correct rankings and first-gallery results weakened from 475/704 to 470/704 hits and 17/2392 to 18/2392 unfamiliar accepts. It reached 9424/11088 original hits, one below the required 9425. All arms had zero wrong known accepts. Repeated searches are dependent. No promotion.

The energy feature combines mask density and the distribution of query energy. Isolate these components before attributing gains to individualized feature uncertainty. Run [trit.py](trit.py) after kiss_metric from CameraLab. [All outcomes](trit.csv) and [mask audit](trit-retained.csv).
