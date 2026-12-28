"""Isolated camera-free test of local capture, integrity and paired scoring."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import cv2
import numpy as np

from test_webcam import FakeEngine  # Also disables real VideoCapture in this process.
from camera_core import plan
from paired_replay import RecordingSession, replay


class Stub(FakeEngine):
    def __init__(self):
        self.proj = [np.eye(256), np.eye(128)]
        self.refs = []
        self.seen = []

    def fronts(self, im, bg):
        step, label, _ = map(int, im[0, 0])
        self.seen.append((step, int(bg[0, 0, 0])))
        valid = (np.ones(im.shape[:2], dtype=np.uint8), '', 1.)
        missing = (None, 'miss', 1.)
        return dict(background=missing if step == 2 else valid, box=valid,
                    mask=missing if label == 3 else valid), 'remote', .8

    def extract(self, im, mask):
        # B and C have identical visual codes, but opposite brightness.
        _, label, level = map(int, im[0, 0])
        sign = -1 if label == 1 else 1
        hist = np.ones(16) / 16
        base = (np.full(256, sign), np.full(128, sign), hist, np.array([.1, .2]))
        return base, hist, np.full(2, level)


def run():
    seed = 71
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'local run'
        session = RecordingSession(Stub(), folder, seed)
        expected = {}
        seen = []
        for step, task in enumerate(plan(seed), 1):
            if step == 20:
                try:
                    replay(folder, Stub())
                except ValueError:
                    pass
                else:
                    raise AssertionError('Incomplete session accepted')
            assert session.task == task
            stage, _, label, _ = task
            if stage == 'empty':
                background = step
            else:
                seen.append((step, background))
            im = np.full((144, 192, 3), step, np.uint8)
            im[0, 0] = step, ('', 'A', 'B', 'C').index(label), 35 if label == 'C' else 210
            expected[folder / 'frames' / f'{step:02d}.png'] = im.copy()
            session.take(im)
            im.fill(0)  # Simulate a reused camera buffer.

        assert session.task is None
        assert set(folder.rglob('*.png')) == set(expected)
        for path, original in expected.items():
            assert np.array_equal(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), original)
        manifest = folder / 'manifest.json'
        assert json.loads(manifest.read_text(encoding='utf8'))
        report = session.replay()
        for mode in ('original', 'guard'):
            result = report[mode]
            assert result['box']['recognized'] == 6
            assert result['box']['enrolled'] == 2
            assert result['box']['unfamiliar_scored'] == 3
            assert result['background']['enrolled'] == 1
            assert result['background']['known_scored'] == 0
            assert result['mask']['unfamiliar_scored'] == 0
            assert result['mask']['rejected_unfamiliar'] == 0
        assert report['original']['box']['false_accepts'] == 3
        assert report['guard']['box']['false_accepts'] == 0
        assert report['guard']['box']['rejected_unfamiliar'] == 3

        fresh = Stub()
        assert replay(folder, fresh) == report
        assert fresh.seen == seen  # One detection per object frame across both layouts.
        # A valid PNG with changed pixels must fail integrity checks.
        path = folder / 'frames' / '20.png'
        changed = expected[path].copy()
        changed[-1, -1, 0] ^= 1
        assert cv2.imwrite(str(path), changed)
        try:
            replay(folder, Stub())
        except ValueError:
            pass
        else:
            raise AssertionError('Altered PNG accepted')
    print('PASS: lossless 20-frame recording, paired decisions, repeat replay, tamper rejection')


if __name__ == '__main__':
    run()
