"""Local lossless captures and paired scoring. Never open a camera on replay."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import cv2
import numpy as np
from threadpoolctl import threadpool_limits

import light64
from camera_core import plan, T
from compare_camera import ARMS, Comparison, CompareSession, GuardEngine, SHA, summary


def write_file(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(data)
    temp.replace(path)


def write_json(path, data):
    write_file(path, json.dumps(data, indent=2, allow_nan=False).encode())


def pixels(raw):
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None or im.shape != (144,192,3) or im.dtype != np.uint8:
        raise ValueError('Expected a 192 x 144 color capture')
    return im


class RecordingSession(CompareSession):
    objects = {'A':'Mug', 'B':'White controller', 'C':'Black controller'}
    def __init__(self, engine, folder, seed):
        self.entries = []
        super().__init__(engine, folder, seed)
        (self.folder/'frames').mkdir()

    def save(self):
        write_json(self.folder/'manifest.json', dict(version=1, seed=self.seed,
                   objects=self.objects, frames=self.entries, complete=self.task is None))

    def take(self, im):
        if self.task is None:
            raise ValueError('Already complete')
        step = self.index + 1
        ok, encoded = cv2.imencode('.png', im)
        if not ok or not np.array_equal(im, pixels(encoded)):
            raise ValueError('Lossless capture check failed')
        raw = encoded.tobytes()
        write_file(self.folder/'frames'/f'{step:02d}.png', raw)
        self.entries.append(dict(step=step, task=self.task, sha256=hashlib.sha256(raw).hexdigest()))
        if self.task[0] == 'empty':
            self.bg = im.copy()
        self.index = step
        self.current = self.analysis = None
        if self.task is None or self.task[0] == 'empty':
            self.bg = None
        self.save()
        return dict(step=step, invalid='', prediction='')

    def replay(self):
        return replay(self.folder, self.engine)


def load(folder):
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    tasks = plan(manifest['seed'])
    if (manifest['version'] != 1 or not manifest['complete']
            or len(manifest['frames']) != len(tasks) or len(tasks) != 20):
        raise ValueError('Incomplete or unsupported recording')
    frames = []
    for i, (task, entry) in enumerate(zip(tasks, manifest['frames']), 1):
        path = folder/'frames'/f'{i:02d}.png'
        if entry['step'] != i or list(task) != entry['task'] or not path.is_file():
            raise ValueError(f'Missing or misplaced frame {i}')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise ValueError(f'Changed frame {i}')
        frames.append((task, pixels(raw)))
    return frames


class Layout:
    def __init__(self, engine, mode, cache):
        self.layout, self.cache = mode, cache
        self.proj, self.refs = engine.proj, engine.refs

    def extract(self, im, mask):
        view = self.cache[id(mask)]
        if isinstance(view, ValueError):
            raise view
        return view

    def pack(self, views):
        return light64.pack(self, views, self.layout)

    def compare(self, view, records):
        return light64.compare(self, view, records, self.layout)[0]


def replay(folder, engine=None):
    folder = Path(folder)
    frames = load(folder)
    if engine is None:
        engine = GuardEngine()
    cache = {}
    runs = {mode:Comparison(Layout(engine, mode, cache)) for mode in ('original','guard')}
    rows = {mode:[] for mode in runs}
    for step, (task, im) in enumerate(frames, 1):
        cache.clear()
        if task[0] == 'empty':
            bg = im
            fronts, name, conf = {a:(None,'',0.) for a in ARMS}, '', None
        else:
            fronts, name, conf = engine.fronts(im, bg)
            for mask, _, _ in fronts.values():
                if mask is not None and id(mask) not in cache:
                    try:
                        cache[id(mask)] = engine.extract(im, mask)
                    except ValueError as error:
                        cache[id(mask)] = error
        for mode, run in runs.items():
            batch = run.process(step,task,im,fronts,name,conf)
            for row in batch:
                mask = fronts[row['method']][0]
                view = cache.get(id(mask))
                row.update(p50='', p85='', B_ranges='')
                if isinstance(view,tuple):
                    row.update(p50=float(view[2][0]), p85=float(view[2][1]))
                rec = run.gallery[row['method']].get('B')
                if mode == 'guard' and rec is not None:
                    row['B_ranges'] = json.dumps(rec[56:60].tolist())
            rows[mode].extend(batch)
    results = {}
    for mode, data in rows.items():
        output = io.StringIO(newline='')
        writer = csv.DictWriter(output, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
        write_file(folder/f'{mode}.csv', output.getvalue().encode())
        results[mode] = summary(data)
    write_json(folder/'paired.json', dict(results=results, cutoff=T, bytes_per_object_per_method=64,
               detector_sha256=SHA, manifest_sha256=hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest()))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder.resolve()
    os.chdir(Path(__file__).resolve().parent)
    with threadpool_limits(1):
        print(json.dumps(replay(folder), indent=2))
