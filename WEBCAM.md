# Live webcam pilot

This is a guided local test of the frozen RGB method. It compares single captures, not adjacent video frames. See [the preflight](WEBCAM-PLAN.md) and [printable rotation guide](rotation.pdf).

## First session

1. Pick **A and B** from two similar-looking objects you can distinguish yourself. Choose another item as **C**. Mark each front near the base. Keep labels out of view. Never enroll C.
2. Tape the guide to a matte surface. Secure the camera facing the side of the object, high enough to see the base. Use the same spot for every capture. Set a plain backdrop and diffuse room light. Close other apps using the webcam.
3. On Windows, double-click **Start Camera Lab.cmd**. Select camera 0, then **Start camera**. If it shows the wrong view, click Stop and try index 1. Wait for auto-exposure to settle. The camera stays off until you click Start camera.
4. With the guide in place but no object or hands, press **Space** once. Then center A and capture its front at **0Â°, 20Â°, 50Â°, 70Â°**. Repeat for B. Angles are absolute and rely on manual alignment. Keep your hands out. Check the green outline follows the object before capturing. If the empty background was wrong, stop and start a new session. A rejected frame stays on the same step.
5. Follow the randomized A/B/C prompts at **160Â°**. The difference from 70Â° is a quarter turn. Keep the object upright. Change lighting only when prompted and capture a fresh empty scene for each change. Use a second bulb setting, then a fixed side flashlight. Keep both light and camera still during each block. Do not shine the flashlight into the lens.
6. After **20 accepted captures** the app releases the camera. Click **Results** for trials.csv and summary.json in the timestamped session folder. Stop ends the session early, Esc exits. Both release the camera. Start again to repeat with a fresh enrollment. Keep failed sessions when reporting outcomes.

## Reading results

Each pilot includes three backgrounds, eight enrollment captures and nine scored tests. A and B contribute six known returns. Direct crossings count how often the other record reached the cutoff even if the correct record won. The three C probes measure acceptance of an unfamiliar item. Invalid requests are logged separately. Predictions are hidden during collection. Scores are similarities, not probabilities. Nine tests cannot certify 85% recognition or a false-match rate below 1%. A change mask can fail under shadows or camera exposure shifts. Keep results separate from the archived dataset.

No frames, clips, embeddings or enrolled records are written by the app. Only timestamps, prompts, error messages, scores, decisions and summary metadata are retained locally. The 64-byte claim covers one packed enrolled appearance, excluding the encoders, banks, UI, temporary enrollment features and background. Sessions are excluded from Git. No automatic publishing.

## Developer setup

Use Python 3.11 with Tk, Pillow, the repository dependencies and CUDA PyTorch. Follow the [image replay setup](README.md) for the external DINO source/checkpoint, SigLIP 2 folder and COIL/ALOI features. With those caches present, run `python prepare_camera.py` once to prepare features/live_banks.npz. This file and model weights are intentionally excluded from Git. Launch with `python webcam.py` in the project directory. The runtime needs only webcam.py, camera_core.py, camera_features.py, board44.py, the shared bank file, the SigLIP 2 config and weights and the Torch Hub DINO source and checkpoint.

For offline verification use `python test_webcam.py` in the full benchmark checkout with the raw archives available. The test blocks physical camera access, simulates a complete session, and compares the live matcher with archived ALOI examples 449, 788 and 294. The initial host check reproduced 144 cached records exactly and all 216 decisions (maximum absolute score difference below 0.000001). Eleven archived frames passed the GPU path, with A, B and unknown decisions agreeing. Real webcam results remain unmeasured.
