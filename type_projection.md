# Equal-type contrastive adaptation before 64-byte packing

[ILIAS](https://openaccess.thecvf.com/content/CVPR2025/papers/Kordopatis-Zilos_ILIAS_Instance-Level_Image_retrieval_At_Scale_CVPR_2025_paper.pdf) motivates shared multi-domain linear adaptation. [HashNet](https://openaccess.thecvf.com/content_ICCV_2017/papers/Cao_HashNet_Deep_Learning_ICCV_2017_paper.pdf) studies gradients for binary codes. We adapt our [earlier sign training](learnbits.md) to the [excluded-type experiment](category_drop.md). Both reviewers approved before scoring.

Use the same eight fits. Compare unchanged KISS to 24 full-batch CPU steps on its first 184 DINO and 128 SigLIP columns. Backbones frozen. Unit centered embeddings, pooled opposing enrollment, hard signs (zero positive), straight-through tanh derivative at unit scale on normalized pooled input projected before sign. Mean branch cosine with continuous queries. Average row and column cross entropy at temperature 0.05 separately per side, start and panel, so repeated views never compete. Other IDs in the same panel compete, including possible related products. Balance seven catalog types equally, then spins within type and starts within spin. Original six 40-spin training panels at zero plus 12 refs per retained extra type at zero and retained opposite half at four starts. Each gradient step has 1% of initial branch norm and total drift is projected to at most 10%. No epoch selection.

Recompute bank, heads, offsets and grouped gates per arm. Verify zero-step counts against frozen controls, family roles, exclusion, training loss, pre-bank training bit flips, drift, packing and paired changes. Loss omits bank correction and unfamiliar rejection. Better ranking may coexist with more false matches. Report first and rolling two-view catalog +/-90, >=85% correct and both errors <1%. Development only.

## Results

Run type_projection.py from CameraLab. A failed line search in the first pillow fit stopped the initial run. We restarted the full study with a fallback that retries abnormal L-BFGS-B termination from the same initialization with 100 line search trials. Solver success and gradient checks are unchanged. All eight zero-step counts matched. All eight [training losses](type-projection-training.csv) decreased. Before bank correction, 162228/1260768 DINO and 93633/877056 SigLIP training bits changed. [Calibration audit](type-projection-audit.csv) and [paired counts by fold, category and angle](type-projection.csv).

|Arm|First hits /1408|First unfamiliar /1688|First false pairs /66704|Rolling hits /68112|Rolling unfamiliar /91672|Rolling false pairs /3447136|Rolling wrong known|
|---|---:|---:|---:|---:|---:|---:|---:|
|Frozen|1175|48|181|56141|2987|7876|145|
|Trained|1125|34|347|54707|3080|15092|109|

Rolling results after adaptation

|Excluded type|Rank 1|Accepted correct|Accepted unfamiliar|False pairs|
|---|---:|---:|---:|---:|
|Light fixture|21421|18632/21472|375/38064|924/1288320|
|Pillow|19489|13034/21296|2171/37272|4818/1267200|
|Planter|13486|12573/13552|446/10168|4598/508288|
|Stool|11758|10468/11792|88/6168|4752/383328|

Reject this adaptation. Paired changes reconcile to 1425 gains and 2859 losses, 870 additional unfamiliar accepts and 777 prevented. Correct leaders clearing the raw threshold increased from 56389 to 57402, still below 57896 needed. The final confidence check rejected 2695 of those leaders versus 248 previously. Stools alone lost 1198 net correct decisions with identical top-rank counts. Lower training loss failed to improve transfer. All 387 objects are development data, repeated across overlapping searches. No independent images scored.
