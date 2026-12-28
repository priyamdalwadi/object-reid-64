"""Experimental layout. Never mix records from different modes."""
import cv2
import numpy as np
from camera_core import Engine, T
from camera_features import preprocess

MODES = ('original', 'hsv', 'compact', 'light')

def extract(engine, im, mask):
    base = Engine.extract(engine, im, mask)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[mask > 0]
    levels = np.percentile(gray, [50, 85])
    hsv = preprocess(im, mask)[1][2]
    return base, hsv, levels

def select(view, mode):
    base, hsv, _ = view
    a, b, h, c = base
    return a, b, hsv if mode == 'hsv' else h, c

def pack(engine, views, mode):
    if mode not in (*MODES, 'guard'):
        raise ValueError(mode)
    inputs = [select(v, mode) for v in views]
    record = Engine.pack(engine, inputs)
    if mode in ('compact', 'light', 'guard'):
        hist = np.mean([v[2] for v in inputs], axis=0)
        z = np.rint(15*np.sqrt(hist)).astype(np.uint8)
        record[48:56] = (z[::2] << 4) | z[1::2]
        record[56:60] = 0
        if mode in ('light', 'guard'):
            levels = np.stack([v[2] for v in views])
            record[56:60] = np.rint(np.r_[levels.min(0), levels.max(0)])
    assert record.shape == (64,) and record.nbytes == 64
    return record

def compare(engine, view, records, mode):
    raw = Engine.compare(engine, select(view, mode), records,
                         chroma4=mode in ('compact', 'light', 'guard'))
    if mode not in ('light', 'guard'):
        return raw, raw
    bounds = np.stack(records)[:,56:60].astype(float)
    levels = view[2]
    if mode == 'guard':
        k = raw.argmax()
        lo, hi = bounds[k,:2], bounds[k,2:]
        brighter = np.all((levels > 2*hi) & (levels-hi > 45))
        darker = np.all((2*levels < lo) & (lo-levels > 45))
        if brighter or darker:
            return np.minimum(raw, np.nextafter(T, -np.inf)), raw
        return raw, raw
    delta = np.abs(levels - np.clip(levels, bounds[:,:2], bounds[:,2:]))
    adjusted = raw - np.maximum(delta - 25, 0).mean(1)/255
    # A veto cannot redirect an identity to the runner-up.
    k = raw.argmax()
    if (raw == raw[k]).sum() > 1 or adjusted[k] < T:
        adjusted = np.minimum(adjusted, np.nextafter(T, -np.inf))
    return adjusted, raw
