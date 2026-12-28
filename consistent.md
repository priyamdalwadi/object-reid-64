# Reconstructing neural directions from the same bits

Two reviewers approved twelve paired ALOI development arms. Related [one-bit reconstruction](https://arxiv.org/abs/2207.03427) motivates checking sign consistency. This is a projected heuristic without sparsity assumptions or a convergence claim.

Use [tight frames](tight.md) at all four seeds with the same two eight-byte palettes. Reproduce each original score pipeline. Compare normalized projection of the signs into the learned row span and the same initialization followed by eight iterations. For width w and projection P, the shared projector is P transpose P divided by w. Each iteration replaces each signed component below 0.3/sqrt(w) by that margin, restores signs, projects and normalizes. Return zeros for norms below 1e-12. Score by dot product with the unchanged continuous unit query then apply existing compensation and clipping. Discard temporary vectors. No extra per-ID data. Use the same decoder on both support paths. Refit ID30, offsets, 24-pair and independent half-gap gates each time.

Verify baseline and projector, report valid sign and margin violations, reconstruction and score distortion, clipping, rank, both errors, shared footprint and decoding cost. Enforcing a margin may bias directions and violations may return after projection. No selecting seeds or using reserve objects.
