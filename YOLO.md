# Camera Lab · Three front ends

[Protocol and preflight](YOLO-PLAN.md) · [Paired summary](frontends/summary.csv) · [All trials](frontends/trials.csv) · [Rotation guide](rotation.pdf)

## Run the pilot

Close the previous Camera Lab window so the webcam is free. Double-click **Compare YOLO.cmd** or run `python webcam_compare.py`. Select a webcam and click **Start camera**. The models load locally before the camera opens. Stop ends the session and Esc exits. The original single-method mode remains available in **Start Camera Lab.cmd**.

1. Secure the camera facing the side of the object, slightly above the table. Use a plain matte backdrop and even light. Keep the guide fixed. Pick two similar A and B objects with visible features, plus unfamiliar C.
2. Take the empty background with the guide in place. Center one object's body over the white cross, holding its base at a marked position. Remove hands. The thumbnails show the exact foreground pixels each method would use.
3. Tap Space once per prompt. Enroll A and B at 0°, 20°, 50° and 70°. Test A, B and C at 160° in the prompted order under three lighting conditions. Capture an empty scene after each lighting change. Only the background method needs these frames. Enrollment remains fixed.
4. For a scored run, capture even if a thumbnail says Miss. A failed method cannot block the others. Do not change angles or retry just one method. If practicing, start a new session before collecting results.
5. Click Results to open sessions/compare. Each timestamped folder contains a summary.json and trials.csv. No webcam images or embeddings are written by this app. Session files and model weights stay outside Git. A nine-query pilot cannot certify an error rate below 1%.

A transparent, reflective or steeply viewed object can disappear from YOLO even when obvious to a person. Check a common opaque object first. A preview miss is a localization failure, not a decision that an object is unfamiliar.

## What is held constant?

Background subtraction uses the empty frame. YOLO11n-seg runs once per displayed 192 × 144 frame, using size 640 internally. Select the highest-confidence non-person detection whose box contains the center. The rectangular arm retains every pixel inside that box and the mask arm retains only its predicted foreground. This compares two outputs of one segmentation model. No class name or intended label enters the identity decision. The preview and capture share a single inference for the displayed frame.

Each arm uses its own four-view record with 48 semantic bytes, 12 color bytes and 4 interval bytes. The packed record is checked at runtime. Each method needs **64 bytes per enrolled object**. Side-by-side comparison needs up to 192 bytes per identity, plus shared models, bank, background and transient working memory. The gallery never borrows another arm's record. Missing any enrollment view makes that identity unavailable in that arm. The two-way decision requires both enrolled identities. Scores use the unchanged cutoff 0.44465957847848475.

Known hits include all attempted known trials in the denominator. A missed foreground or incomplete gallery counts against recognition. Unfamiliar false accepts divide only by scored unfamiliar probes. Report missing probes separately. Direct crossings count the wrong record reaching the cutoff even if the correct one wins. Joint counts include only known trials scored by all three methods. The three CSV rows for a step share a capture. Both YOLO rows report the same shared front-end call, so do not add those times.

## Offline comparison on RTX 2080 Ti

These are controlled ALOI composites, **not webcam performance**. For each scene there were 20 predetermined pairs, 40 enrollment identities, 40 known probes and 20 absent probes. All methods had the same 220 nonempty frames per scene. The shadow scene used shadows for both enrollment and queries. Actual room-light trials keep the first enrollment.

| Scene | Method | Usable regions / 220 | Enrolled / 40 | Known hits / 40 | Known scored / 40 | Unfamiliar scored / 20 | Mean mask IoU | Median foreground ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Flat | Background | 205 | 35 | 29 | 30 | 14 | 0.856 | 0.74 |
| Flat | Box | 96 | 11 | 6 | 6 | 2 | 0.322 | 8.88 |
| Flat | Mask | 96 | 11 | 6 | 6 | 2 | 0.423 | 8.88 |
| Shadow | Background | 145 | 21 | 12 | 12 | 3 | 0.372 | 0.70 |
| Shadow | Box | 94 | 10 | 0 | 0 | 0 | 0.317 | 10.03 |
| Shadow | Mask | 94 | 10 | 0 | 0 | 0 | 0.414 | 10.03 |

Masks localized foreground better than boxes on average, counting missing regions as zero. YOLO frequently missed centered candidates on this mixed set of household objects. The requirement for four valid views of both identities compounded these misses. Only six known probes in the flat scene were jointly scorable. All three got those six correct. None were jointly scorable under shadows. No scored unfamiliar query was falsely accepted, but neither YOLO arm could score even one under shadows. No claim about sub-1% error or general superiority follows. Clean composites favor subtraction. Timings include the full segmentation inference for either YOLO arm, excluding camera I/O, display and feature encoding. No power measurement was made.

## Setup and verification

Follow [the webcam setup](WEBCAM.md) first. The comparison additionally uses Ultralytics 8.3.99, CUDA and the official [YOLO11n-seg checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt) at models/yolo11n-seg.pt. Checksum verification occurs before loading. The model and Ultralytics package are external dependencies, not included in this repository or covered by its MIT license. Review the [Ultralytics license terms](https://www.ultralytics.com/license) for use of the combined application. Credit to the Ultralytics team and the original dataset and encoder authors named in the [preprint](https://doi.org/10.5281/zenodo.25695961).

Run `python test_compare.py` for paired camera-free UI and failure tests. With the ALOI archives and v2 ID/pair files available, run `python bench_frontends.py` to regenerate the two tables. Wall-clock times and numeric results can differ across hardware. The local installation was additionally exercised with both real encoders and YOLO using simulated blank frames. The camera was disabled during these tests.

### On-screen angle guide and controller pilot

The yellow preview arrow starts at six o'clock and advances clockwise from the original reference. Each tick is 10 degrees. Align the mug handle (A) or the gap between the grips of a face-up, powered-off controller (B and C). The overlay is drawn on the Tk canvas only. Perspective makes screen angles approximate. Use a measured physical guide to validate rotation.

Pre-run review for this variant identified controller detection misses, perspective, wear and model differences as potential confounds. Enroll A and the first controller B. Reserve a different-color controller C as unfamiliar. This tests rejection of one similar object, without isolating color. Count each known miss against recognition and report unscored C trials separately. Three C trials cannot validate a sub-1% false-match rate.

### Optional brightness guard

Run Compare Brightness.cmd or python webcam_compare.py --guard. The original launcher is unchanged. Start a fresh gallery. The incompatible guard layout uses 48 bytes of visual codes, 8 bytes of chroma, 4 bytes for brightness ranges and the original 4 bytes of saturation/position bounds. Model weights, temporary tensors and shared references remain outside this per-object budget.

Results go to sessions/guard. The before_A and before_B columns are compact scores before the guard, not the original six-bit scores. A brightness_veto of 1 means a proposed match became Unknown. Decision scores are capped just below the threshold on a veto to prevent reassignment. The guard uses a single gallery per method. See [development results](color-results.md). Validate with new physical trials before relying on it.

### Local paired recording

Launch Record and Replay.cmd or python webcam_paired.py. Only this mode saves images. Each Capture stores one lossless 192 x 144 PNG of the input crop without overlays. No continuous video. Keep personal information out of view. Files remain under sessions/paired until removed. Stopping retains partial captures. Incomplete sessions cannot be scored.

After 20 captures the webcam closes and both layouts replay automatically. To repeat without a camera run python paired_replay.py "sessions/paired/SESSION_FOLDER" from the app directory. This replaces derived original.csv, guard.csv and paired.json, leaving PNGs and manifest unchanged. Use the same software and weights. Replay checks hashes, computes detection once per object frame and shares masks and extracted features. Timings exclude shared work. Guard before scores are a compact control. See original.csv for the six-bit baseline.

The archive is separate from the 64-byte per-object appearance budget. Six independent galleries benchmark three front ends and two layouts. A mug, B white controller, C black controller. Run python test_replay.py for simulated camera-free checks. Both pre-live reviews cleared the implementation. Glare and box background may defeat the guard. See REPLAY-PLAN.md.
