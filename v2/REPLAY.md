# Reproduction instructions

Use a separate checkout. Generated files replace tracked counts. Keep the original clone untouched as a comparison source.

## Reconstruct version 1

Export or check out public revision 0e69ffb into a new directory. Follow that revision's image replay instructions with the external archives and models. Retain the source-file layout in both COIL archives. For CUDA use matching torch and torchvision builds. The SigLIP checkpoint revision and preprocessing inputs are in the supporting archive. Only use trusted local model code. Keep features empty except for the four raw archives in that folder, with coil.zip at the root. Verify that every command succeeds. For an additional guard against comparing the shipped tables to themselves, move the four expected output files outside the checkout before starting. They are gray-controls.csv, matched43.csv, matched43-pairs.csv and summary43.csv.

After replay, from a separate unmodified version 2 checkout run:

```sh
python check44.py /path/to/replayed-v1
```

This compares each CSV in order, treating floating cutoff differences separately. It assumes the same external Torch Hub directory and Python environment for capture and replay. A matching output alone does not verify that all commands ran.

## Version 2

Start from the version 2 code with the reconstructed caches and raw inputs in the same locations. The published ID and pair lists are already frozen. To regenerate the screens only, supply the CLIP model specified in the supplement under models/clip and use the optional commands below in a scratch checkout.

```sh
python fresh44.py screen
python -c "from screen41 import screen; from prepare27 import ORDER; screen(ORDER[60:100],'v2/calibration_pairs')"
```

Compare these outputs with the committed lists before proceeding. The hash audit needs 60 more historical identities than the v1 replay. The first command supplies those caches.

```sh
python -c "from rgb30 import prepare; from validate32 import FRESH; prepare(FRESH)"
python fresh44.py extract
python validate44.py
python fair44.py
python control45.py
```

The fresh validation, seed comparison and size controls have separate purposes. Read PLAN.md and CONTROL.md before interpreting the results. Run hardware measurements after compute jobs have finished.

```sh
python board44.py --real
python encoder44.py
```

For a device without the original image caches, copy board44.py alone to a system with NumPy and threadpoolctl. Run the following from a terminal and save the JSON with the board model, OS, power mode, clocks and cooling conditions.

```sh
python3 board44.py --iterations 2000 > board.json
```

The default mode uses seeded synthetic arrays with the same dimensions. It tests CPU scoring portability only. It cannot measure recognition, camera throughput or encoder feasibility. For an actual energy test use a separately logged board input meter and mark the measured query window. Integrate watts over the timed interval, divide joules by completed queries and report the idle baseline separately. Exclude setup, model loading and warmup from steady-state measurements. Log thermals and throttling. Do not infer energy from rated power.
