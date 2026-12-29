# Open-Set Object Re-identification at 64 Bytes per Object

[Priyam Dalwadi](https://orcid.org/0009-0007-6385-407X) Â· [Zenodo DOI 10.5281/zenodo.25695961](https://doi.org/10.5281/zenodo.25695961) Â· [Preprint](combined.pdf) Â· [Supporting tables](combined-tables.zip) Â· [All six methods](summary43.csv)

**[Version 2 working results](v2/README.md) Â· [One-page brief](v2/brief.pdf) Â· [Replay instructions](v2/REPLAY.md)** â€” New objects exposed look-alike failures. Version 1 remains archived on Zenodo.

## Current validation status

[Blind test on 57 additional rug families](rug_blind.md) | The 64-byte bounding-box control passed the rolling check (90.13% correct, 0.125% unfamiliar accepts, 0.012% false pairs) but reached only 82.95% recognition in the first gallery. The primary perspective-corrected method reached 98.46% rolling recognition with 1.09% unfamiliar accepts. Neither passed both checks. [Training and calibration](rug_planar.md) used 88 other rug families.

**The 64-byte method has not met all three targets on independent lookalikes.** We require at least 85% correctly accepted quarter-turn queries, fewer than 1% of unfamiliar queries accepted by the gallery and fewer than 1% of wrong individual pairs above the verification threshold. Rejections count against recognition.

### Two-view fingerprint with learned matching

The latest independently tested model enrolls opposing views in one 64-byte record. A query uses one image at a catalog quarter turn from both views. Each gallery contains 22 objects of one product type. The two models use different training folds and their results are pooled below.

| Rolling searches | Correct accepted | Unfamiliar accepted | False pairs |
|---|---:|---:|---:|
| [Development, same types in training](margin_blend.md) | 58179/68112 (85.42%) | 902/91672 (0.98%) | 2838/3447136 (0.08%) |
| [Independent, 185 new families](blend_transfer.md) | 19085/32560 (58.61%) | 321/15160 (2.12%) | 4114/1017280 (0.40%) |
| [Development, tested type omitted](category_drop.md) | 56141/68112 (82.42%) | 2987/91672 (3.26%) | 7876/3447136 (0.23%) |

The independent trial failed. Rolling searches reuse images and objects. The 64 bytes exclude the shared encoders, training bank and working memory. [Transfer checks on earlier chairs, sneakers and vehicles](blend_domains.md) include unmeasured angles for sneakers and vehicles.

### Earlier reference-based method

| 22-object galleries | Correct accepted | Unfamiliar accepted | False pairs |
|---|---:|---:|---:|
| [Development](reference.csv) | 246/264 (93.18%) | 5/528 (0.95%) | 54/17160 (0.31%) |
| [Independent catalog test](final-results.csv) | 123/176 (69.89%) | 18/299 (6.02%) | 2122/10274 (20.65%) |

The independent test used new categories. The right object ranked first in 173/176 cases, but many correct matches fell below threshold. Duplicate screening left one fewer pillow than planned. The locked setup uses front and back enrollment, separate quarter-turn queries and 12 labeled reference objects per category. Shared networks, setup parameters and identifiers are outside the 64-byte record. These are PC tests, with no Jetson power claim.

[Protocol, category results and transfer checks](rejection.md) | [Single-view chair validation](quarter.md) | [Physical ALOI turntable](turn.md) | [Separate two-object lookalike challenge](pairs90.md) | [Earlier uncompressed study](local-study.md)

## Archived study

Can a camera recognize an object 90Â° beyond its last enrollment view while rejecting unfamiliar objects? Four enrollment images at 0Â°, 20Â°, 50Â° and 70Â° form a single record. A query at 160Â° tests the full gap. The gallery holds two identities. Shared encoders, reference banks, temporary memory and IDs are outside the 64-byte appearance budget.

| Orthogonal hybrid | Recognition at gap | Worst unfamiliar acceptance across all probes |
|---|---:|---:|
| COIL-20 development | 85.27% | 0.842% |
| Grayscale ALOI transfer | 73.42% | 2.799% |
| Fixed-camera RGB ALOI | 96.06% | 0.652% |

The RGB test uses different objects and calibration. All three hybrids passed pooled RGB targets. Every hybrid exceeded 1% false matches in at least one look-alike direction. These retrospective comparisons use overlapping offline trials. No board measurements are claimed.

## Guided webcam pilot

[Three-way background, YOLO box and YOLO mask comparison](YOLO.md) · [Results](frontends/summary.csv)

[Setup and test steps](WEBCAM.md) · [Printable rotation guide](rotation.pdf) · [Pre-run review](WEBCAM-PLAN.md)

## Verify the published summary

From the repository root run `python summarize43.py` with Python 3.11. It uses only the standard library and the two matched43 CSV files. Check `git diff -- summary43.csv`. This verifies aggregation only.

## Replay from images

Use a working copy because scripts write caches and replace tables. Install a CUDA-compatible PyTorch and torchvision pair and `python -m pip install -r requirements.txt`. The original extraction uses CUDA. Checkpoint revisions, normalization and object lists are in the supplement. Obtain inputs separately under the providers' terms.

* Place the processed [COIL-20](https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php) archive at coil.zip and [COIL-100](https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php) at features/coil-100.zip.
* Place [ALOI](https://aloi.science.uva.nl/aloi/) quarter-resolution archives in features/ as aloi_grey_red4_view.tar, aloi_red4_view.tar and aloi_mask4.tar, uncompressed.
* Place the [DINO](https://github.com/facebookresearch/dino) source in facebookresearch_dino_main under torch.hub.get_dir() and its ViT-S/8 checkpoint at checkpoints/dino_deitsmall8_pretrain.pth under that directory root. Save [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) in models/siglip2. The frozen CLIP pair list is included. Only rescreening requires models/clip.
* Run in order from the root.

```sh
python extract.py
python external.py
python encoders.py siglip2
python external_siglip.py
python paper_gray.py
python rgb30.py
python -c "from rgb30 import prepare; from screen41 import NEW; prepare(NEW)"
python -c "from cue39 import build, IDS, np; from screen41 import NEW; np.save('features/cue39.npy',build(IDS)); np.save('features/cue41.npy',build(NEW))"
python matched43.py
python summarize43.py
```

The matched replay checks against archived counts and uses gray-controls.csv for the grayscale hybrids. Numerical differences across library versions can trigger parity assertions. The public export trims the historical tracker and manuscript packaging steps. The full v1 image replay was checked on the original host. See [environment details](v2/replay.json) and the [OpenCV caveat](v2/README.md). See paper_rgb.py for the camera-cue controls.

## Credit and licensing

Code is [MIT](LICENSE). The preprint and result tables are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No images, pretrained weights or third-party model source are distributed. Credit goes to the COIL and ALOI creators, DINO, SigLIP 2 and CLIP teams and the researchers behind the compression and matching methods cited in the paper. OpenAI Codex and AI agents assisted with design, implementation, checks and drafting.

## Independent turntable validation

[Locked 420-object ALOI test](validation_lock.md) missed the 85% recognition target. At 64 bytes per enrollment the primary galleries achieved 81.06% correct accepted, 0.56% unfamiliar accepts and 0.37% false pairs. See the plan for setup assumptions, panel variation and uncertainty.

## Camera position and cross-dataset transfer

[Relative shape and standardized crops](relative_shape.md) removed absolute endpoint coordinates. The [frozen ETH-80 test](eth_transfer.md) of 80 new objects at labeled quarter turns missed all three performance targets. First-gallery recognition was 61.36%, unfamiliar accepts 16.38% and false pairs 11.10%. Each enrollment still occupies 64 bytes, excluding shared models, references and working memory.

## Same-category training and independent transfer

[Four training losses](lookalikes.md) and [identity-level calibration](identity_gate.md) achieved a pooled development pass with the within-panel head. The [new-family validation](family_transfer.md) met the point targets for tables but failed pooled recognition and raw pair verification across four categories. The same fixed 64-byte method scored 65.91% correct accepted, 0.625% unfamiliar accepts and 1.22% false pairs in the primary galleries.

## Learned open-set confidence

[Development selection](confidence_floor.md) met the pooled point targets. [Independent transfer](confidence_transfer.md) missed all three accuracy targets on the six evaluable categories, despite table and rug passes. Only nine mirrors and seven wall art objects survived the duplicate filter, so the planned eight-category validation is incomplete. The first six galleries yielded 59.09% accepted recognition, 1.67% unfamiliar accepts and 2.75% false pairs at 64 bytes per enrollment.

## Four starting angles on similar products

The [cyclic comparison](probe_gallery.md) reuses 387 ABO products across lights, pillows, planters and stools. Each search uses a 22-product gallery. Enroll opposite views and query separately at +90 and -90 degrees relative to the first enrollment. Both enrollment views are a quarter turn from each query. We repeat at four starting angles and rotate gallery membership. These are correlated development searches on product listings. The 64 bytes comprise 24 DINO sign bytes, 16 SigLIP sign bytes, 16 appearance means and 8 packed appearance differences. Shared encoders, projections, references, working memory and ID mapping are additional.

The right product ranked first in 67104/68112 known searches. The matcher accepted 58224/68112 correctly (85.48%) and accepted 46 wrong identities. Only 6666/3447136 wrong pairs cleared the raw cutoff (0.19%), yet 1627/91672 searches for an absent product returned a match (1.77%). The latter must stay below 1%. [Repeated errors](probe_pairs.md) involved 57 directed pairs.

[Product encoders](probe_encoder.md), [sign prediction](predict_bits.md), [texture and width](local_four.md), [impostor references](tail_cohort.md), [rejection training](cross_gate.md) and [reflecting each half](half_complete.md) have yet to meet all targets. The earlier [chair, shoe and vehicle comparisons](learned.md) and [hard-negative experiments](local-study.md) use different protocols. Only the chair views among those three have measured quarter turns. No new independent pass or edge hardware result is claimed.
