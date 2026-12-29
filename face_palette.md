# Two dominant colors per face

[MPEG-7 dominant color](https://www.ee.columbia.edu/~sfchang/course/spr/papers/MPEG-7colortexture.pdf) uses image-specific clusters. Our [earlier palette](palette.md) had shared centers. Two reviewers approved a [cyclic](probe_gallery.md) development test. Both favor directed matching because reverse matching may amplify rare colors.

Use up to 4096 evenly spaced eroded foreground samples in row order, converting OpenCV Lab to L in [0,100] and centered a,b. Split by the highest population variance channel (first on ties), initial centers at samples closest to the 10th and 90th percentiles (first on ties). If identical use first minimum and maximum. Ten Lloyd updates, ties to first, duplicate global mean with weights 1 and 0 if degenerate. Fail on empty foreground. Use continuous query means and fractions. Store only centers in enrollment, 6 bits L linear 0..100, 5 bits each a,b at step 2 from -32 to 30, rounded nearest even and clipped. Sort two 16-bit words per face then both faces lexicographically. Replace bytes 16..23 leaving 128 DINO and 128 SigLIP signs plus unchanged 24 appearance bytes. Keep full bank attention and normalize 128 query prefix.

Compare full, zero padding, directed (primary), symmetric and separate. For each query center pick closest enrolled center in Euclidean Lab. Average log1p absolute errors per channel with query fractions. Symmetric also appends the reverse with equal enrollment weights. Separate appends directed errors to each face ordered by weighted mean Euclidean distance. First index wins ties. Refit both heads, shifts and gates. Audit clipping, small clusters below 5%, reversal, parity and paired changes. Stratify unfamiliar searches post hoc by any gallery member within 5 Lab units of query (sample mean vs mean of opposing sample means, diagnostics only). Same 387 products, first and rolling, >=85% correct at +/-90, both errors <1%, 64 bytes, no independent validation.

## Results

Run face_palette_extract.py then face_palette.py. [Counts](face-palette.csv), [thresholds](face-palette-audit.csv), [paired and similar-color audit](face-palette-paired.csv). Control replay, packed layout and reversal checks passed. Of 6024 photos, none collapsed to one cluster and 147 had minority fraction under 5%. Across 12048 centers, rounding before clipping exceeded range 0 times in L, 325 in a and 544 in b.

First denominators 1408 and 1688. Rolling denominators 68112 known, 91672 absent and 3447136 pairs. Near counts use 46738 absent searches containing any similarly colored enrollment, regardless of which ID won.

|Rule|First hits / unfamiliar|Rolling hits|Unfamiliar by fold|Near errors|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Cyclic|1208 / 19|58224|877 + 750|1111|6666|46|55455|
|Pad|1210 / 19|58284|861 + 770|1096|7150|46|55557|
|Directed|1182 / 19|56717|682 + 692|1135|3938|71|55861|
|Symmetric|1207 / 28|57686|1203 + 812|1642|4202|77|54424|
|Separate|1175 / 23|56425|665 + 839|1221|6072|33|55669|

Directed ranked 118 more searches correctly than cyclic but lost 1507 net accepted hits. It prevented 568 unfamiliar accepts and introduced 315. Errors fell from 516 to 239 on searches without a near color but increased from 1111 to 1135 with one. It reduced pillow errors from 946 to 734 but stool errors rose from 204 to 272. Even its diagnostic optimum fell 2035 short. No variant passed.
