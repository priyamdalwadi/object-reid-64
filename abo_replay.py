"""Run from CameraLab with its frozen assets and a local ABO image root."""
import csv
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from camera_core import Engine, T
import light64
from shoe_cues import CUES, appearance, base, distance, enroll, save

MODES = ('original', 'guard', *CUES)


def inputs(root, dataset):
    path = Path(__file__).with_name('abo-' + dataset + '.csv')
    seen = set()
    data = {}
    with path.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            key = row.get('spin') or row['main_image']
            index = int(row.get('degrees') or row['photo_index'])
            path = root / row['file']
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != row['sha256'] or digest in seen:
                raise ValueError(path)
            seen.add(digest)
            data.setdefault(key, {})[index] = path
    assert len(data) == (22 if dataset == 'chairs' else 60)
    return data


def extract(engine, path):
    im = cv2.imread(str(path))
    h, w = im.shape[:2]
    scale = min(192/w, 144/h)
    w, h = max(1, round(w*scale)), max(1, round(h*scale))
    frame = np.full((144, 192, 3), 255, np.uint8)
    y, x = (144-h)//2, (192-w)//2
    frame[y:y+h, x:x+w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cue, _ = appearance(gray, np.full_like(gray, 255))
    return light64.extract(engine, frame, np.ones(gray.shape, np.uint8)), cue


def winner(raw, passed, indices):
    best = indices[raw[indices] == raw[indices].max()]
    return int(best[0]) if len(best) == 1 and passed[best[0]] else -1


def evaluate(engine, records, mode, view, cue, truth):
    # Select winners on pre-veto scores. Each candidate also gets a singleton
    # verification decision, including the brightness veto on non-winners.
    _, raw = light64.compare(engine, view, records, base(mode))
    assert np.isfinite(raw).all()
    passed = raw >= T
    available = np.zeros(len(raw), bool)
    for i, record in enumerate(records):
        if mode in CUES:
            d = distance(record, cue, mode)
            available[i] = d is not None
            if d is not None and d > .25:
                passed[i] = False
        elif mode == 'guard' and passed[i]:
            final, single = light64.compare(engine, view, [record], mode)
            assert abs(single[0] - raw[i]) < 1e-6
            passed[i] = final[0] >= T
    ids = np.arange(len(raw))
    wrong = ids[ids != truth]
    known = winner(raw, passed, ids)
    unknown = winner(raw, passed, wrong)
    return dict(correct=int(known == truth), wrong_id=int(known not in (-1, truth)),
                false_accept=int(unknown >= 0), false_pairs=int(passed[wrong].sum()),
                pairs=len(wrong), cue_pairs=int(available.sum()), comparisons=len(ids))


def run(engine, root, dataset, train, probes):
    data = inputs(root, dataset)
    galleries = {m: [] for m in MODES}
    for paths in data.values():
        views = [extract(engine, paths[i]) for i in train]
        for mode in MODES:
            record = enroll(engine, views * (4 // len(train)), mode)
            assert record.shape == (64,) and record.nbytes == 64
            galleries[mode].append(record)
        del views
    rows = []
    for truth, (key, paths) in enumerate(data.items()):
        for i in probes:
            view, cue = extract(engine, paths[i])
            for mode in MODES:
                result = evaluate(engine, galleries[mode], mode, view, cue, truth)
                rows.append(dict(dataset=dataset, views=len(train), key=key,
                                 probe=i, mode=mode, **result))
    assert len(rows) == len(data)*len(probes)*len(MODES)
    save(root / f'{dataset}-{len(train)}-scores.csv', rows)
    for mode in MODES:
        subset = [r for r in rows if r['mode'] == mode]
        totals = {k: sum(r[k] for r in subset) for k in result}
        yield dict(dataset=dataset, views=len(train), mode=mode, probes=len(subset), **totals)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    with threadpool_limits(1):
        engine = Engine()
        results = []
        for args in [('chairs', [0], [90, 270]), ('chairs', [0, 20, 50, 70], [160]),
                     ('sneakers', [0], [1, 2, 3, 4]), ('sneakers', [0, 1, 2, 3], [4])]:
            results.extend(run(engine, root, *args))
            save(root / 'abo-results.csv', results)
            print('Completed', args, flush=True)
