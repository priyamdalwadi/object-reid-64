"""Load the locked ETH-80 quarter-turn views from CameraLab's verified archive."""
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import tarfile

import cv2
import numpy as np


ARCHIVE = Path('eth80-cropped256.tgz')
SHA256 = '3552a8199bbf011bcc795364496430dbf936816f89b96ddb7a28af67cc6e6c95'
ANGLES = (0, 90, 180, 270)


def load_eth():
    """Return interleaved object IDs, categories, BGR views and binary masks."""
    with ARCHIVE.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise ValueError('ETH-80 archive hash mismatch')
    with tarfile.open(ARCHIVE, 'r:gz') as archive:
        names = [m.name for m in archive if m.isfile()]
        if len(names) != len(set(names)):
            raise ValueError('Repeated ETH-80 file names')
        groups = defaultdict(list)
        for key in {name.split('/')[1] for name in names}:
            groups[re.sub(r'[0-9]+$', '', key)].append(key)
        if len(groups) != 8 or any(len(g) != 10 for g in groups.values()):
            raise ValueError('Expected eight classes of ten objects')
        for group in groups.values():
            group.sort(key=lambda s: hashlib.sha256(s.encode('utf-8')).digest())
        classes = sorted(groups) * 10
        ids = [groups[c][j // 8] for j, c in enumerate(classes)]
        targets = {}
        for i, key in enumerate(ids):
            for j, angle in enumerate(ANGLES):
                base = f'eth80-cropped256/{key}/'
                stem = f'{key}-090-{angle:03d}'
                targets[base + stem + '.png'] = (i, j, False)
                targets[base + 'maps/' + stem + '-map.png'] = (i, j, True)
        if len(targets) != 640 or not set(targets).issubset(names):
            raise ValueError('Incomplete ETH-80 quarter-turn manifest')
        images = np.empty((80, 4, 256, 256, 3), np.uint8)
        masks = np.empty(images.shape[:-1], np.uint8)
        inverted = 0
        # Read in archive order to avoid repeated backward gzip seeks.
        for member in archive.getmembers():
            if member.name not in targets:
                continue
            i, j, is_mask = targets.pop(member.name)
            with archive.extractfile(member) as src:
                data = np.frombuffer(src.read(), np.uint8)
            flag = cv2.IMREAD_GRAYSCALE if is_mask else cv2.IMREAD_COLOR
            frame = cv2.imdecode(data, flag)
            dest = masks if is_mask else images
            if frame is None or frame.shape != dest.shape[2:] or frame.dtype != np.uint8:
                raise ValueError(f'Unexpected ETH-80 view format: {member.name}')
            if is_mask:
                binary = frame > 0 if frame.max() <= 1 else frame >= 128
                border = np.concatenate((binary[0], binary[-1], binary[1:-1, 0], binary[1:-1, -1]))
                if border.sum() * 2 == border.size:
                    raise ValueError(f'Ambiguous mask border: {member.name}')
                if border.sum() * 2 > border.size:
                    binary = ~binary
                    inverted += 1
                masks[i, j] = binary
            else:
                images[i, j] = frame
    if targets:
        raise ValueError('Unread ETH-80 files')
    support = masks.sum(axis=(2, 3))
    print('ETH-80 masks', support.size, 'inverted', inverted,
          'empty', int((support == 0).sum()), 'area pixels min/median/max',
          int(support.min()), float(np.median(support)), int(support.max()), flush=True)
    return ids, classes, images, masks
