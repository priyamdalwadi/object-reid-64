# One byte for relative proportions

[Aspect ratio variation in vehicle ReID](https://arxiv.org/abs/2407.07842) and [our recurrence audit](recurring_pairs.md) motivate testing shape differences. Both reviewers approved and expect thin side views to be difficult. Keep both [spread_offset](spread_offset.md) conf0.5 controls, refit with first 184 DINO signs and renormalized corresponding query coordinates. Keep original projection and centroid correction before truncation. Pad byte index 23 for neutral or store mean log2 foreground width/height across opposing views clipped to [-3,3] mapped to 0..255 with nearest-even rounding. Same quarter_extract box, full frame fallback for low support, positive dimensions required.

Use decoded enrollment minus continuous query log2 ratio. Add signed, absolute, log1p(16 times absolute), exp(-16 times absolute) and the four differences versus the primary runner. Test additive (primary margin) and gap-interacting verifier refits with identical four-start calibration. Report paired decisions by start, category and thin query (width under half height), clipping and raw parity among shortened arms. No exclusions. Same 387 development products, first and rolling 22-entry galleries at +/-90, 64 bytes, >=85% correct and both errors <1%. No independent evaluation.

## Results

[Counts](aspect-byte.csv), [threshold audit](aspect-byte-audit.csv), [paired changes](aspect-byte-paired.csv). First denominators 1408 and 1688. Rolling denominators 68112, 91672 and 3447136. Hindsight optimizes on evaluation labels separately by fold.

|Arm|First hits / unfamiliar|Rolling hits|Unfamiliar|False pairs|Wrong known|Hindsight hits|
|---|---:|---:|---:|---:|---:|---:|
|margin_conf0.5|1207 / 15|58014|939|2486|97|58519|
|rank_conf0.5|1208 / 15|58088|950|2596|91|58856|
|margin_base|1208 / 15|58100|990|2574|97|58269|
|margin_add|1203 / 15|58019|999|2574|63|58967|
|margin_interact|1203 / 15|58039|1009|2574|63|58891|
|rank_base|1208 / 15|58138|975|2640|91|58628|
|rank_add|1199 / 14|57957|939|2574|62|59132|
|rank_interact|1198 / 14|57993|956|2640|74|59042|

Run aspect_byte.py from CameraLab after spread_offset. Both full controls reproduced and all other bytes matched. Neutral base ignores the new byte. No evaluation enrollment clipped (counts recorded once per start under thin=0). The margin additive arm gained 5 net hits over full and 60 additional unfamiliar accepts, losing 81 hits with 9 extra accepts versus neutral. Thin views gained 36 net hits against full. Rank additive matched the best prior unfamiliar count of 939 but with 57 fewer hits. Every arm still produced 272 stool false accepts. Even though retrospective limits improved for the new features, the calibrated decisions fail. Keep the full margin_conf0.5 baseline. No independent claims.
