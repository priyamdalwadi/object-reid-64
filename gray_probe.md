# Does suppressing color expose texture on similar products?

[GreyReID](https://arxiv.org/abs/1908.05142) combines RGB and grayscale for people. Two agents reviewed before extraction. Test a second frozen pass on the identical single query. Convert RGB 224 crop to .299R+.587G+.114B and replicate to three channels before original normalizations. Verify files, model hashes and alignment. Record batch time separately from single-query GPU timing.

Retain [cyclic](probe_gallery.md) enrollment, original bank, raw scores, query adjustment and ranking. Compare unchanged, enlarged confidence regression (primary), mixed secondary, and both. Enlarge query-only confidence inputs with the two grayscale embeddings centered on original training probes, normalized and divided by sqrt(2), plus original-to-gray cosine changes standardized with weighted regression training statistics. Mix by normalizing the equal sum of unit RGB and gray query embeddings before original centering and projection. Use the same frozen secondary head, original Lab and unchanged primary margin. Refit cyclic confidence targets and ridge .1 with unchanged roles. Recalibrate gates jointly. Verify byte parity, primary score parity, paired changes by winner color difference and query chroma (mean Euclidean Lab a,b distance across valid bands, split at 10 codes, neutral 128.5). Grayscale may hurt color-based rejection. Same 387 development objects, measured +/-90, >=85% accepted, <1% both errors, 64 bytes. No independent validation.

## Outcome

Run gray_probe_extract.py then gray_probe.py from CameraLab. All 6024 images checked against SHA-256 and the cache order verified. On this PC's RTX 2080 Ti, extraction took 92.61 s after model initialization, including loading images. With one 224 RGB crop already on GPU, a grayscale pass through both networks took 16.27 ms median and 16.40 ms p90 over 30 synchronized repetitions after five warm-ups. Excludes the RGB pass and matching. No Jetson measurement.

[Counts](gray-probe.csv), [cutoffs](gray-probe-audit.csv), [paired outcomes](gray-probe-paired.csv). Enrollment bytes, primary scores, ranking and control rows reproduced. Joint calibration can change raw cutoffs.

|Method|First hits /1408|First unknown /1688|Rolling hits /68112|Unfamiliar folds /46632 and /45040|Raw /3447136|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|---:|
|Cyclic|1208|19|58224|877 + 750|6666|46|55455|
|Extra inputs|1173|24|56115|840 + 700|3718|79|55493|
|Mix|1183|24|56553|834 + 714|3718|70|55450|
|Both|1171|26|55972|850 + 799|4950|72|55633|

Extra inputs prevented 348 and added 220 unfamiliar accepts on higher chroma, but prevented 103 and added 144 on lower chroma. Among similar-color winners this arm gained 525 and lost 2375 correct hits. Every arm failed the unfamiliar target on both folds. No justification for added inference cost here. Repeated development searches only.
