# First vehicle benchmark

Two agents reviewed data access, baselines and evaluation before scoring. [VehicleID](https://pkuml.org/resources/pku-vehicleid.html) and [VeRi-776](https://vehiclereid.github.io/VeRi/) require author access. This separate nighttime benchmark uses Ruozheng Li's [NiVe1303 v1](https://data.mendeley.com/datasets/42wv2svztx/1), CC BY 4.0. No photos or per-vehicle scores redistributed. Camera prefixes do not establish a measured 90-degree change, return visits or same-model lookalikes. Plates are not explicitly masked.

Use the published train/test split. Within each split sort eligible IDs by SHA256 of the decimal ID. Take the first 300 as known and the next 300 as absent. Use one deterministic image per probe, chosen in SHA256 path order from query (or train), with an enrollment photo available under a different camera prefix in gallery (or train). Use the first such enrollment photo in SHA256 order. No unknown records in the gallery. Exclude ineligible identities before sampling and disclose counts.

Compare the original single-photo 64-byte record, 512-bit random hyperplane hashing with Hamming on the same concatenated DINO/SigLIP embeddings, and the same hashing on [OpenVINO vehicle-reid-0001](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/public/vehicle-reid-0001) OSNet. Use Gaussian hyperplanes with seed 2026. Also report uncompressed OSNet cosine as a 2048-byte reference. These are independent baselines, not replications of DVHN or ShuffleSKLSH. Frozen feature extractors, standard RGB OSNet preprocessing, original white letterbox for our pipeline. No new model training.

Use one threshold per method. From training unknown probes permit at most two of 300 maxima to pass. Also require below 1% pooled training nonmate pair passes. Use the lowest threshold satisfying both. Reject tied top scores. Report unique rank-one, accepted correct, accepted wrong known, accepted unknown, and wrong pairs including unknown comparisons. Scores and thresholds use no camera or identity labels as features. The 64-byte budget excludes shared assets and scratch memory.

## Initial results

All 703 train and 600 test IDs were eligible and disjoint. All 1800 selected image files were distinct by SHA256. See [calibration](vehicle-train.csv) and [held-out counts](vehicle-test.csv). Original and DINO-SigLIP-LSH each ranked 12/300 correctly. OSNet-LSH got 61/300 and uncompressed OSNet 60/300. No method correctly accepted any of the 300 known probes after gating. OSNet-LSH accepted one wrong ID on known probes and zero unknowns. Cross-prefix positives competed with distractors that could share the query prefix.

## Second diagnostic locked before scoring

Both reviewers approved fixing gallery prefix N and probe prefix S for positives and all negatives. Of 703 training and 600 test identities, 693 and 594 respectively have both required prefixes. Use first 290 known and next 290 unknown in the same hash order per split. Same scoring and gate fitting procedure, calibrated afresh on the corresponding training subset. Report genuine score medians, unknown maximum score medians, rank hits and thresholded results. The changed gallery and subset limit comparisons.

## Reproduction

Use the CameraLab environment with the shared DINO and SigLIP checkpoints and the reference banks from prepare_camera.py. This run used Python 3.11.5, NumPy 1.26.4, Pillow 12.0.0, ONNX Runtime 1.23.2 CPU for OSNet, PyTorch 2.7.1+cu118 and Transformers 4.51.3 for the GPU encoders.

1. Download [NiVe1303 v1](https://data.mendeley.com/datasets/42wv2svztx/1). Place the inner NiVe1303.zip under ROOT as nive-verified.zip. The script reads images directly from the archive.
2. Save the [OSNet ONNX weights](https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/vehicle-reid-0001/osnet_ain_x1_0_vehicle_reid.onnx) as vehicle.onnx in ROOT. The script checks the archive and model against their published hashes.
3. From CameraLab run `python path/to/vehicle_nive.py ROOT` and `python path/to/vehicle_nive.py ROOT --fixed`. The latter uses N gallery and S probe prefixes. Both versions write training and test aggregate CSVs under ROOT. The first run originally omitted the two score median columns.
4. For both LSH variants larger scores correspond to fewer bit differences. The original uses camera_core.Engine with one view repeated for packing. Raw similarities across different methods are not comparable. The OSNet reference stores unit float32 vectors. No plate reader, timestamps, tracking or camera IDs are used in the visual match.

The first benchmark is the primary result. The second is exploratory because it uses many of the same vehicles after inspection of the first result.

## Results on test identities

| Test | Method | Bytes | Ranked first | Correct accepted | Wrong known ID | Known rejected | Unknown accepted |
|---|---|---:|---:|---:|---:|---:|---:|
| Mixed, 300 per group | Original | 64 | 12 | 0 | 5 | 295 | 4 |
| Mixed | DINO-SigLIP-LSH | 64 | 12 | 0 | 2 | 298 | 1 |
| Mixed | OSNet-LSH | 64 | 61 | 0 | 1 | 299 | 0 |
| Mixed | OSNet cosine | 2048 | 60 | 0 | 2 | 298 | 0 |
| Fixed, 290 per group | Original | 64 | 2 | 0 | 3 | 287 | 3 |
| Fixed | DINO-SigLIP-LSH | 64 | 4 | 0 | 6 | 284 | 2 |
| Fixed | OSNet-LSH | 64 | 24 | 0 | 2 | 288 | 3 |
| Fixed | OSNet cosine | 2048 | 29 | 0 | 6 | 284 | 2 |

[Fixed training counts](vehicle-ns-train.csv) and [fixed test counts](vehicle-ns-test.csv). Fixed test medians for the best unknown candidate exceeded the genuine medians for every method. For instance the OSNet hash had 155 differing bits for the median best unknown match versus 185 for the median genuine pair. Keeping the complete OSNet vector still gave low ranking accuracy. Threshold changes alone cannot achieve 85% here. Prioritize a vehicle encoder trained for nighttime view changes and an independent test set before claiming improvements.
