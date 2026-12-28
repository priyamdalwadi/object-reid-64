"""Deterministic ALOI splits and image loading, run from CameraLab."""
from operator import index
from pathlib import Path
import random
import tarfile

import cv2
import numpy as np


ANGLES = (0, 90, 180, 270)
_ROUNDS = ((2026, 20), (27, 160), (32, 60), (41, 60), (44, 120))
# ELKI manual1.arff.gz groups these with previously seen IDs 382 and 764.
_DUPLICATES = {380, 775}


def development_ids():
    """420 previously selected IDs in the original sampling order."""
    pool = set(range(1, 1001))
    result = []
    for seed, count in _ROUNDS:
        chosen = random.Random(seed).sample(sorted(pool), count)
        result.extend(chosen)
        pool.difference_update(chosen)
    return result


def reserved_ids():
    """578 candidates after excluding development and annotated duplicates."""
    return sorted(set(range(1, 1001)) - set(development_ids()) - _DUPLICATES)


def _read(path, ids, mask):
    wanted = {f'{key}_r{angle}.png': (i, j)
              for i, key in enumerate(ids) for j, angle in enumerate(ANGLES)}
    shape = (144, 192) if mask else (144, 192, 3)
    out = np.empty((len(ids), len(ANGLES), *shape), dtype=np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR
    seen = set()
    with tarfile.open(path, 'r:') as archive:
        for entry in archive:
            name = entry.name.rsplit('/', 1)[-1]
            # The mask archive identifies the frontal image by camera number.
            if mask and name.endswith('_c1.png'):
                name = name[:-7] + '_r0.png'
            if name not in wanted:
                continue
            if not entry.isfile() or name in seen:
                raise ValueError(f'Invalid or duplicate member {entry.name} in {path}')
            with archive.extractfile(entry) as src:
                raw = np.frombuffer(src.read(), dtype=np.uint8)
            image = cv2.imdecode(raw, flag)
            if image is None or image.shape != shape:
                raise ValueError(f'Invalid image {entry.name} in {path}')
            out[wanted[name]] = (image > 0) if mask else image
            seen.add(name)
    missing = wanted.keys() - seen
    if missing:
        raise ValueError(f'{path} lacks {len(missing)} images including {min(missing)}')
    return out


def load(ids, root='../rewind-lab/features'):
    """Read requested IDs in order, with ANGLES on axis 1.

    Returns uint8 BGR images [N,4,144,192,3] and 0/1 masks [N,4,144,192].
    No fallback or exclusion is applied to empty foregrounds.
    """
    ids = [index(i) for i in ids]
    if not ids or len(set(ids)) != len(ids) or not all(1 <= i <= 1000 for i in ids):
        raise ValueError('Expected distinct ALOI IDs from 1 through 1000')
    root = Path(root)
    return (_read(root / 'aloi_red4_view.tar', ids, False),
            _read(root / 'aloi_mask4.tar', ids, True))
