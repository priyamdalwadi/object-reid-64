# One fixed matcher across ten development galleries

Two reviewers approved this retrospective study. Following the [group study](panel_tilt.md), smooth is primary, within and tilted smooth are controls. Each model fits once on all six original [training groups](lookalikes.md), using their training means and the same 64-byte pooled DINO, SigLIP and Lab records. Freeze both gates from all six calibration groups using the [raw rule](gallery_center.md), allowing 823 calibration nonmates and zero unfamiliar winners. Reproduce existing within and smooth weights and check original evaluation counts at their original gates before transfer.

Evaluate original evaluation roles and separately the four additional [rotation development panels](rotation.md) with all nonreference spins, both directions, 22 enrollments, first and all cyclic starts. Use only the cached inputs to the original encoder, no reference adjustments. Abort for invalid comparisons or reused spins or image hashes. Verify all image hashes and transitive metadata family overlap across roles including unused references before scoring. Keep primary membership even if families overlap. For sensitivity remove all extra-panel objects whose family appears more than once across the full manifest, retain order and regenerate shifts without replacements. Flag groups with fewer than 23 survivors.

Report counts, distinct unfamiliar IDs accepted, worst categories and direction. These panels were previously examined. Repeated shifts are dependent, and even a pass would require new independent validation.

## Results

[Overlap audit](fixed-coverage.csv) and [per-panel decisions](fixed-transfer.csv). The original weights and original-gate counts reproduced. All 4668 images had distinct verified hashes. Each of the extra 387 evaluation and 48 unused reference objects had its own family among 1167 spins. No invalid comparisons. The singleton sensitivity was identical. As in [NIST identification evaluation](https://pages.nist.gov/frvt/html/frvt1N.html), a search for someone absent from a gallery is a separate error opportunity from a single pair comparison. The application here is product identification.

| Group and model | First hits | First unfamiliar | First false pairs | Rolling hits | Rolling unfamiliar | Rolling false pairs |
|---|---:|---:|---:|---:|---:|---:|
| Original smooth |227/264|0/240|33/10824|9218/11088|13/10080|1452/454608|
| Original within |221/264|0/240|31/10824|8978/11088|13/10080|1496/454608|
| Original tilted smooth |228/264|0/240|34/10824|9267/11088|2/10080|1496/454608|
| Extra smooth |114/176|5/598|65/16852|9593/17028|596/62858|8514/1740464|
| Extra within |115/176|7/598|80/16852|9710/17028|521/62858|9372/1740464|
| Extra tilted smooth |113/176|5/598|66/16852|9590/17028|585/62858|8690/1740464|

The fixed primary model missed recognition on both rolling groups. Sofas fell to 962/1848 despite perfect ranking. Among extra categories it ranked 16719/17028 known queries correctly but accepted just 9593, including 4825 positive and 4768 negative turns. All seven wrong known accepts came from stools. Pillows were weakest at 1118/5324 hits. Stools had 319/6030 unfamiliar accepts and 2002/194568 false pairs. Planters had 200/8470 and 2970/257488. Both categories exceeded both error limits even though the pooled rates were below one percent. Thirty distinct extra objects caused the 596 unfamiliar accepts. No model supports deployment. A useful next diagnostic is whether any global pair and confidence cutoffs could satisfy the constraints even with hindsight.
