# SigLIP vision adaptation for instance retrieval

Two agents reviewed this development study. [SigLIP 2](https://arxiv.org/abs/2502.14786) supplies the second neural feature. Its attention pooling may learn to focus on object-specific details. Compare the pretrained model and two independent updates: the entire vision pooling head (probe, attention, layer norm and MLP) or the final transformer block alone. Keep post-encoder normalization frozen. Gradients in the latter arm traverse the frozen pool. Replay the cached training inputs before fitting and verify the unchanged model and training records.

Use [last block training](last_block.md) on the same 960 training views, adjacent bidirectional normalized softmax at 0.07, eval mode with gradients, seed 2026, 48 AdamW steps at 3e-5 and no checkpoint selection. Recenter each representation on only those views, reuse 128 Gaussian signs, verify all DINO and Lab bytes unchanged. Evaluate each backbone with both [verifier pools](separate_head.md), refitting scaler, smooth weights and thresholds on the same roles. Verify both pretrained controls. Record gradient norms, trainable parameters, training bit balance, score separation and paired decisions against the corresponding pretrained verifier. Equal steps need not imply equal capacity. Better ranking can worsen rejection.

Only the 387 extra development products at the same four starts enter evaluation. Retain 22-product cyclic galleries and first galleries, 64 bytes per record, 85% accepted at +/-90 degrees and under 1% each false pairs and unfamiliar accepts. No independent validation.

## Findings

[Run sig_block.py](sig_block.py) in CameraLab after patch_stats and separate_head. [Training](sig-training.csv), [fits](sig-fit.csv), [margins](sig-margin.csv), [per-angle counts](sig-block.csv). Both controls reproduced. Replaying the frozen block and pooling head matched the full forward exactly, with minimum cosine 0.99999976 against stored training descriptors and all 15360 training record bytes identical. Every run retained the other 48 bytes. Training had nonzero gradient norms and no gradients on the frozen model. Pooling updated 7087104 parameters and the final block 7087872. The weights replace existing shared parameters. No extra per-object fields.

| SigLIP | Verifier | Ranked first | Eligible | Accepted correct | Unfamiliar accepts | False pairs |
|---|---|---:|---:|---:|---:|---:|
| Frozen | Same |65030|54343|41023|2102|40106|
| Pool | Same |65286|59440|40202|2169|85404|
| Block | Same |65790|60078|35783|1462|70356|
| Frozen | Separate |65131|57895|45961|3548|62832|
| Pool | Separate |65488|60972|42634|2702|110572|
| Block | Separate |65782|60728|41440|2265|91608|

Denominators are 68112 known, 251432 unfamiliar and 6961856 nonmate pairs. The four adaptations eliminated accepted wrong known decisions, but all exceeded 69618 false pairs. All four also lost correct accepts relative to their matched frozen control. The best trained count (pool, separate) gained 242 and lost 3569 hits. First galleries for this arm had 478/704 correct, 42/2392 unfamiliar and 1019/67408 false pairs.

In the separate verifier pool the compressed SigLIP mean genuine lead over the strongest rival rose from 0.229 to 0.297 (pool) and 0.306 (block). Positive training bit fractions were 50.17%, 50.11% and 50.53% with no constant bit. Gains on these familiar categories did not deliver safe acceptance on the extra products. The repeated galleries are dependent. Keep the frozen baseline. No independent validation warranted.
