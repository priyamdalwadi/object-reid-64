# Reconstructing neural directions from the same bits

Two reviewers approved twelve paired ALOI development arms. Related [one-bit reconstruction](https://arxiv.org/abs/2207.03427) motivates checking sign consistency. This is a projected heuristic without sparsity assumptions or a convergence claim.

Use [tight frames](tight.md) at all four seeds with the same two eight-byte palettes. Reproduce each original score pipeline. Compare normalized projection of the signs into the learned row span and the same initialization followed by eight iterations. For width w and projection P, the shared projector is P transpose P divided by w. Each iteration replaces each signed component below 0.3/sqrt(w) by that margin, restores signs, projects and normalizes. Return zeros for norms below 1e-12. Score by dot product with the unchanged continuous unit query then apply existing compensation and clipping. Discard temporary vectors. No extra per-ID data. Use the same decoder on both support paths. Refit ID30, offsets, 24-pair and independent half-gap gates each time.

Verify baseline and projector, report valid sign and margin violations, reconstruction and score distortion, clipping, rank, both errors, shared footprint and decoding cost. Enforcing a margin may bias directions and violations may return after projection. No selecting seeds or using reserve objects.

## Results

[Runner](consistent.py), [decoder](sign_decode.py), [all counts](consistent.csv) and [audit](consistent-coverage.csv). Run in CameraLab after tight. The four controls reproduced. Enrollment neural bytes were identical within each seed. Audit averages weight branches, panels and seeds equally on fully usable identities. Reconstruction cosine is relative to the continuous projected enrollment. Error is mean absolute score difference from the full mapped cosine before compensation.

| Decoder | Cosine | Mate error | Nonmate error | Sign violations | Below margin | Microseconds per record and branch |
|---|---:|---:|---:|---:|---:|---:|
| Original |0.8007|0.1639|0.0605|0|0|0.09|
| Project |0.8793|0.1003|0.0526|1.105%|6.33%|1.21|
| Project + 8 |0.8848|0.0959|0.0511|0|8.38%|9.40|

The margin check is strict and includes near-boundary values. No audited comparison exceeded the compensation clipping bound. PC batch times exclude bit unpacking, model setup and scoring. The two float64 projectors cost 278528 shared bytes per fitted model. No reconstructed vector persists with a record.

| Seed | Decoder | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unknown /99120 | False pairs /2568720 |
|---|---|---:|---:|---:|---:|---:|
|2026|Original|107|5|15161|754|10494|
|2026|Project|109|5|15204|746|10450|
|2026|Project + 8|109|5|15160|721|10516|
|2027|Original|108|6|15215|708|12848|
|2027|Project|110|6|15151|677|12936|
|2027|Project + 8|110|6|15178|674|12958|
|2028|Original|114|6|15364|848|12034|
|2028|Project|113|6|15467|899|12232|
|2028|Project + 8|114|6|15401|879|11880|
|2029|Original|106|5|14869|616|11242|
|2029|Project|105|5|14844|598|10516|
|2029|Project + 8|106|4|14890|587|9966|

Projection averaged 14.25 additional rolling hits. Eight more iterations reduced the average gain to five despite lower score errors. No accepted wrong known matches or valid top ties. Every modified arm exceeded 330 unfamiliar accepts on panel two. All 2028 first-gallery aggregates passed, including the control. No rolling arm reached 15708. Keep the baseline. This evidence favors improving the features themselves over additional decoding work. No reserve evaluation.
