# Separate compression choices for DINO and SigLIP

Two reviewers approved this development trial. [Asymmetric quantization](https://proceedings.neurips.cc/paper/2019/file/a32d7eeaae19821fd9ce317f3ce952a7-Paper.pdf) and [our pulse study](pyramid.md) motivate varying how each network's continuous query is matched to the enrolled direction. Freeze [majority bounds](clean_bounds.md), extra endpoint distances, original twin color palettes, ID30, 24 and half-gap first calibration. No injected pixels or reserve.

Use 20/12 and 16/16 neural bytes, DINO first. For each choose Gaussian signs (G) or eigenbasis pulses (P) independently. Use literal prefixes from the 2026 parent streams (256 and 128 columns), fit-only eigenvectors and existing pulse totals, zero fallback, branch normalization and common compensation. Refit both support paths, heads and gates. Verify GG20 and PP16 controls before other variants. Check serialized signs, pulse round trips and 32 plus 32 layout. No per-record selector or continuous enrollment data. Compare paired changes against PP16, both directions, first and rolling errors and branch effects within each allocation. Score scales and thresholds may interact even at equal byte counts. Repeated galleries are dependent.

## Results

Run [mixed_codec.py](mixed_codec.py) from CameraLab after clean bounds. [All results and paired changes](mixed-codec.csv). Original controls reproduced first. Both branches used the same 32-byte region for every arm, and all sign-prefix, pulse and byte checks passed. The suffix gives DINO bytes. G means Gaussian signs and P means signed eigenbasis pulses.

| Method | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 | Wrong known |
|---|---:|---:|---:|---:|---:|---:|
| PP16 |113|6|15636|884|9284|15|
| GP16 |113|13|15815|1067|10494|15|
| PG16 |116|9|15678|1134|10120|29|
| GG16 |115|17|15861|1455|10186|29|
| PP20 |112|8|15656|1025|10208|15|
| GP20 |113|13|15851|1132|8888|29|
| PG20 |116|11|15658|1167|9746|29|
| GG20 |114|16|15680|1395|9570|29|

Switching DINO alone from pulses to signs with SigLIP pulses gained 179 and 195 hits at 16 and 20 DINO bytes. With SigLIP signs the gains were 183 and 22. Switching SigLIP alone to signs increased unfamiliar accepts in every comparison. Moving four bytes from SigLIP to DINO changed hits by +20, +36, -20 and -181 for PP, GP, PG and GG respectively.

GP16 gained 254 and lost 75 hits relative to PP16. Its unfamiliar counts were 653, 68 and 346 per 33040. It exceeded the pooled rolling limit by 76 and first limit by six. PP16 alone met the pooled rolling unfamiliar budget but missed 72 hits. Every arm exceeded 330 unfamiliar accepts on at least one panel. No independent validation or default change.
