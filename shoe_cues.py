"""Replay a shoe session with four bytes of signed appearance features."""
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

import light64
from camera_core import Engine, decide
from paired_replay import load

CUES = ('shape', 'detail', 'both')
MODES = ('original', 'guard', 'compact') + CUES


def appearance(gray, background):
    h, w = gray.shape
    delta = gray - background
    border = np.ones((h, w), bool)
    border[8:-8, 8:-8] = False
    change = np.clip(abs(delta - np.median(delta[border])), 0, 255).astype('uint8')
    threshold, _ = cv2.threshold(change, 0, 255, cv2.THRESH_OTSU)
    mask = (change > max(30, threshold)).astype('uint8')
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        filled = cv2.drawContours(np.zeros_like(mask), [contour], -1, 1, -1)
        y, x = np.nonzero(filled)
        xy = np.column_stack((x, y))
        center = xy.mean(0)
        if np.linalg.norm(center - [w/2, h/2]) <= .35 * min(w, h):
            break
    else:
        return None, 'no central contour'
    if not .02 <= filled.mean() <= .60:
        return None, 'area'
    xy = xy - center
    values, vectors = np.linalg.eigh(xy.T @ xy)
    if values[0] <= 0 or values[1] < 2.25 * values[0]:
        return None, 'aspect'
    axis = vectors[:, 1]
    levels = gray[y, x]
    s = xy @ axis
    u = (s - s.min()) / np.ptp(s)
    gap = levels[u >= 2/3].mean() - levels[u <= 1/3].mean()
    if abs(gap) < 5:
        return None, 'ambiguous ends'
    if gap < 0:
        axis = -axis
        u = 1 - u
    lateral = xy @ [-axis[1], axis[0]]
    bands = np.minimum((4*u).astype(int), 3)
    shape, detail = [], []
    for i in range(4):
        t, g = lateral[bands == i], levels[bands == i]
        if not t.size:
            return None, 'empty band'
        mid = np.percentile(t, [5, 95]).mean()
        side = t > mid
        ref = np.percentile(g, 90)
        if ref <= 0 or side.all() or not side.any():
            return None, 'invalid band'
        darkness = np.maximum(0, ref - g) / ref
        shape.append(mid / (.1 * np.ptp(lateral)))
        detail.append((darkness[side].mean() - darkness[~side].mean()) / .15)
    return (np.clip([shape, detail], -1, 1) + 1) / 2, 'valid'


def encode(cue, mode):
    if mode == 'both':
        a, b = 1 + np.rint(14 * cue).astype(np.uint8)
        return (a << 4) | b
    return 1 + np.rint(254 * cue[CUES.index(mode)]).astype(np.uint8)


def distance(record, query, mode):
    code = record[56:60]
    if query is None or not code.any():
        return None
    if mode == 'both':
        saved = (np.stack([code >> 4, code & 15]).astype(float) - 1) / 14
    else:
        saved = (code.astype(float) - 1) / 254
        query = query[CUES.index(mode)]
    return float(np.abs(saved - query).mean())


def base(mode):
    return 'compact' if mode in CUES else mode


def enroll(engine, pending, mode):
    record = light64.pack(engine, [v for v, _ in pending], base(mode))
    valid = [c for _, c in pending if c is not None]
    if mode in CUES and len(valid) >= 3:
        mean = np.mean(valid, axis=0)
        record[56:60] = encode(mean, mode)
        assert distance(record, mean, mode) <= .5 / (14 if mode == 'both' else 254) + 1e-8
    assert record.nbytes == 64
    return record


def save(path, rows):
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(folder):
    frames = load(folder)
    with (folder/'full-frame.csv').open() as f:
        archive = {(int(r['step']), r['mode']): r for r in csv.DictReader(f)}
    engine = Engine()
    galleries = {m: {} for m in MODES}
    pending, rows, audit, errors = [], [], [], []
    for step, ((stage, light, label, angle), im) in enumerate(frames, 1):
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if stage == 'empty':
            background = gray
            continue
        view = light64.extract(engine, im, np.ones(im.shape[:2], np.uint8))
        cue, reason = appearance(gray, background)
        audit.append(dict(step=step, stage=stage, label=label, quality=reason))
        if stage == 'enroll':
            pending.append((view, cue))
            if len(pending) == 4:
                for mode in MODES:
                    galleries[mode][label] = enroll(engine, pending, mode)
                pending.clear()
            continue
        for mode in MODES:
            records = [galleries[mode][k] for k in 'AB']
            final, raw = light64.compare(engine, view, records, base(mode))
            prediction = decide(final)
            d = None
            if mode in CUES and prediction in ('A', 'B'):
                d = distance(galleries[mode][prediction], cue, mode)
                if d is not None and d > .25:
                    prediction = 'Unknown'
            if mode in ('original', 'guard'):
                old = archive.pop((step, mode))
                if (label, prediction) != (old['label'], old['prediction']):
                    raise ValueError('Archived decision mismatch')
                errors.append(max(abs(raw[i] - float(old['raw_'+k])) for i, k in enumerate('AB')))
            rows.append(dict(step=step, light=light, label=label, mode=mode,
                             raw_A=raw[0], raw_B=raw[1], distance=d, prediction=prediction))
    assert not archive and len(errors) == 18 and len(rows) == 54
    save(folder/'shoe-cues.csv', rows)
    save(folder/'shoe-quality.csv', audit)
    print('Maximum baseline score drift', max(errors))
    for mode in MODES:
        for label in 'ABC':
            probes = [r for r in rows if r['mode'] == mode and r['label'] == label]
            print(mode, label, [(r['prediction'], r['distance']) for r in probes])


if __name__ == '__main__':
    with threadpool_limits(1):
        run(Path(sys.argv[1]))
