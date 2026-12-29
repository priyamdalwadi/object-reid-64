# Training the transformer to reject the nearest unfamiliar product

Two reviewers approved this development run. [Hard negative mining](https://arxiv.org/abs/1703.07737) and [straight-through gradients](https://arxiv.org/abs/1308.3432) motivate two alternatives to [closed ranking](last_block.md). Keep the same last block, 960 training views, 48 updates, optimizer, seed and panel order. Start each arm independently at original weights. Freeze a detached full training mean at each epoch start, using the original mean initially. Refresh on all training embeddings for deployment.

Center and unit-normalize each view. For query j, average the opposing views j-1 and j+1 modulo four for each product, then unit-normalize. For float training compare by dot product. For sign training use the deployment projection on both sides, unit-normalize projected queries and use gallery signs divided by 16 (zero positive), backpropagating through tanh of the unscaled gallery projection. For each of four directions and 40 products use the true score g and largest score b among the other 39 products, first on ties. This simulates searching without the mate. Average softplus((t-g)/0.05) and softplus((b-t)/0.05) equally. Fix t=0.5 for float and 0.4 for sign. Different thresholds and pooling prevent attributing changes solely to gradient estimation or missing-mate supervision.

Replay original and archived closed training controls. Check suffix and training parity. All arms deploy 64-byte records with the same smooth refit, gate calibration and development panels as last_block. Record online score quantiles, gradient norms, saturation and training bit balance, plus pre/post-compression ranks, paired changes and both errors. The strongest wrong product can be a mislabeled duplicate. Training-only diagnostics do not measure transfer. Keep 85% accepted at measured +/-90 degrees and under 1% each false pairs and unfamiliar accepts. No independent data access.

## Results

[Run open_block.py](open_block.py) from CameraLab after last_block. [Training statistics](open-training.csv) and [per-panel outcomes](open-block.csv). Both archived controls reproduced including float and hashed ranks. Frozen training codes and all suffixes matched. The 64-byte deployment still uses the same binary coding in both new arms. Only the training objective used continuous gallery features in the float arm.

| Training recipe | DINO float first | DINO signs first | Fused first | Accepted correct | Unfamiliar accepts | False pairs |
|---|---:|---:|---:|---:|---:|---:|
| Frozen |60852|58915|65030|41023|2102|40106|
| Closed ranking |62644|61079|64688|37645|1438|89540|
| Missing mate, float |62231|59883|64755|41687|2611|173690|
| Missing mate, sign |61998|59594|64193|39795|2312|240746|

Rolling extra-category denominators are 68112 known, 251432 unfamiliar and 6961856 mismatched pairs. The new arms made zero accepted wrong known decisions, but both failed pair verification. Even the first galleries gave 1709 and 2404 false pairs out of 67408. Correct first-gallery counts were 460 and 447 of 704, with 27 and 20 unfamiliar accepts of 2392. Original-category rolling correct fell from 9218 to 8148 and 7536 of 11088.

In the online training logs the largest wrong score cleared the training threshold 865 then 31 times per 960 searches for float (epochs one and eight), and 875 then 57 for sign. Training thresholds are unrelated to the downstream fitted gates. In epoch eight, projected positive-bit fractions averaged 49.66% and 50.16%. Sign training had at most one constant bit per panel and 0.048% of projected values had tanh derivative under 0.01. Maximum pre-clipping gradient norms that epoch were 3.55 and 14.84. These measurements give little evidence of uniform code collapse.

The downstream verifier learns from the same products as the adapted backbone. Its learned reliance on in-sample feature separation may not transfer. Test this by fitting the downstream verifier on identities excluded from neural adaptation, with a matched frozen control. These are development results only, with repeated galleries. Keep the original baseline and preserve independent data.
