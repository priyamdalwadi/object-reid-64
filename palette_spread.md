# Color differences within each enrollment view

[Image retrieval under changing illumination](https://sites.cs.ucsb.edu/~yfwang/papers/icmcs99.pdf) motivates comparing relative color features. This heuristic removes a common additive shift between two centers in Lab before quantization. No claim of invariance to real lighting. Both reviewers expect a combination with absolute distance to be safer on uniform surfaces.

Replay [face palette](face_palette.md) with identical records, original, padded and directed controls. Subtract the two centers of each face (equivalent to twice its midpoint-centered deviation). Compare continuous query spread to decoded spreads in two ways. Use absolute components or choose one global sign minimizing L2 error, averaging channel errors for equal norms. Take log1p absolute differences by channel, average across faces and append values from the closer face by Euclidean error (average ties). Test both alone and appended to directed (signed plus directed primary). Check order invariance and degenerate examples, report near-uniform spreads below 5 Lab units.

Use the earlier 5-unit near-color rule for absent probes and exclude the true mate when diagnosing known probes. Audit paired changes versus cyclic, keep all searches, refit as before on reused development data only. Same 387 products, 64 bytes, first and rolling, >=85% correct at +/-90, both errors below 1%.

## Results

Run palette_spread.py after the original cache. [Decisions](palette-spread.csv), [gates](palette-spread-audit.csv), [paired changes](palette-spread-paired.csv). Full, padded and directed decisions reproduced. At the 5-unit cutoff 83 of 6024 input views were near-uniform before coding and 97 after decoding. Reversal and tie tests passed.

First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Near counts cover 33478 known searches and 46738 unfamiliar searches with at least one similarly colored wrong record.

|Method|First hits / unfamiliar|Rolling hits|Unfamiliar|Near hits / unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|58224|1627|28718 / 1111|6666|46|55455|
|Pad|1210 / 19|58284|1631|28628 / 1096|7150|46|55557|
|Directed|1182 / 19|56717|1374|28159 / 1135|3938|71|55861|
|Unsigned|1197 / 21|57576|1785|28571 / 1460|3322|151|54276|
|Signed|1204 / 26|58012|1960|28796 / 1568|3652|126|54346|
|Directed + unsigned|1196 / 22|57492|1764|28594 / 1458|3432|102|54406|
|Directed + signed|1200 / 24|57818|1871|28732 / 1547|3586|108|54287|

In the near-color subset, directed plus signed gained 820 and lost 806 hits while increasing unfamiliar errors by 436 vs cyclic. Across all unfamiliar searches it added 659 and prevented 415 errors. The signed-only arm exceeded 85% recognition but had 1960 unfamiliar accepts against 916 allowed. No variant passed. Preserve the original fingerprint. These repeated development searches do not test real illumination changes.
