# Signed pyramid coding of the two neural directions

Two reviewers approved this development-only comparison. [CELT PVQ](https://datatracker.ietf.org/doc/html/rfc6716#section-4.3.4.2) motivates integer pulses on an L1 shell. This is an independent greedy implementation, not a novelty claim. Keep [twins](twins.md) enum32-mean, ID30 and gates (24, half gap), both support adjustments, compensation, splits and all non-neural bytes. Test all four Gaussian seeds 2026-29 and six deterministic arms once each. Pair changes against 2026. No reserve use.

For each fitting fold use the 64 leading eigenvectors in descending order or the first 64 pivoted QR columns of the symmetric map. Use single-threaded LAPACK ordering for ties, largest absolute entry positive (first index). Check rank, projection residual, orthogonality and continuous cosine parity. Allocate DINO/SigLIP 20/12, 16/16 or 12/20 bytes. Greedily add signed pulses maximizing cosine with the pooled enrollment, first index on ties. Choose maximum fixed pulse count with all signed vectors and a zero sentinel fitting, rank from one, decode exactly and normalize. Missing words contribute zero cosine. Queries remain continuous. Recompute all support scores, fit heads and gates separately.

Audit complete-case mate and other cosine distortion before compensation, sparsity, decoder time, shared storage and recognition, false pairs and unknown accepts on first and rolling galleries. Predict lower directional error but possible loss from axis dependence or overconfident scores after compensation. Rolling trials are dependent.

## Results

Run [codec checks](pyramid_codec.py) then [benchmark](pyramid.py) from CameraLab with the twins caches. [All counts](pyramid.csv) and [branch diagnostics](pyramid-coverage.csv). All four controls reproduced [tight](tight.md). Every word round-tripped. Widths 12, 16 and 20 used 26, 43 and 65 pulses, averaging 24.0, 35.0 and 43.7 active coordinates respectively. Continuous cosine changed by at most 1.17e-7. Mean absolute error on mates / others was 0.0468 / 0.0332 for eigenvectors and 0.0488 / 0.0337 for QR versus 0.1652 / 0.0806 for random signs. Two shared float32 bases total 393216 bytes per deployed fit, excluding model, reference banks, software and workspace. Decoding averaged about 25 microseconds per two-branch record in PC batches, excluding normalization and extraction. The 64 bytes cover only persistent object data.

| Method (DINO bytes) | First hits /132 | First unfamiliar /708 | Rolling hits /18480 | Unfamiliar /99120 | False pairs /2568720 |
|---|---:|---:|---:|---:|---:|
| Gaussian mean |109.25|7|15204.75|807.25|10615|
| Eigen 20 |105|6|14725|568|11044|
| Eigen 16 |109|6|15266|672|12672|
| Eigen 12 |109|5|15166|567|11550|
| QR 20 |110|5|15150|591|11836|
| QR 16 |108|6|15185|634|11682|
| QR 12 |110|6|15120|624|10582|

The highest pulse recognition was 82.61% (Eigen 16), with 0.678% unfamiliar and 0.493% false pairs. It missed 442 rolling hits and exceeded the unfamiliar cap on panel 2 (384/33040). Only Eigen 12 kept every panel below the unfamiliar cap. All pulse arms had zero wrong known accepts. QR 16 ranked the right identity first 18183 times but rejected 1043 at the pair floor and 1955 at the confidence gate. Ranking alone overstates usable recognition. Improved cosine fidelity did not solve acceptance calibration. No independent validation or default change.
