"""Separate exploratory replay on all pixels, with no detector."""
import csv
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from paired_replay import load
from camera_core import Engine, decide
import light64


def run(folder):
    frames = load(folder)
    engine = Engine()
    modes = ('original', 'guard')
    galleries = {mode: {} for mode in modes}
    pending = []
    rows = []
    for step, ((stage, light, label, angle), im) in enumerate(frames, 1):
        if stage == 'empty':
            continue
        view = light64.extract(engine, im, np.ones(im.shape[:2], np.uint8))
        if stage == 'enroll':
            pending.append(view)
            if angle == 70:
                for mode in modes:
                    galleries[mode][label] = light64.pack(engine, pending, mode)
                pending.clear()
            continue
        for mode in modes:
            records = [galleries[mode][key] for key in 'AB']
            final, raw = light64.compare(engine, view, records, mode)
            rows.append(dict(step=step, light=light, label=label, mode=mode,
                             raw_A=raw[0], raw_B=raw[1], prediction=decide(final)))
    with (folder/'full-frame.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    with threadpool_limits(1):
        run(Path(sys.argv[1]))
