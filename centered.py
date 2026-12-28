"""Centered 512-bit experiment. The feature cache is offline scratch only."""
import csv
from pathlib import Path
import sys
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from calibration import TASKS, RULES, Engine, inputs, save, trials, fit, counts


def features(engine, path):
    img = cv2.imread(str(path))
    h,w = img.shape[:2]
    scale = min(192/w,144/h)
    w,h = max(1,round(w*scale)),max(1,round(h*scale))
    frame = np.full((144,192,3),255,np.uint8)
    y,x = (144-h)//2,(192-w)//2
    frame[y:y+h,x:x+w] = cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
    return np.stack([np.concatenate(engine.extract(im,np.ones((144,192),np.uint8))[:2])
                     for im in (frame,cv2.flip(frame,1))])


def projection(dim):
    q,r = np.linalg.qr(np.random.default_rng(2026).normal(size=(dim,256)))
    return (q*np.sign(np.diag(r))).astype('f')


def score(gallery,queries,cols,proj):
    center = gallery[cols].mean(0)
    blocks,weights = [],[]
    for sl,p in zip((slice(0,384),slice(384,None)),proj):
        blocks.append((gallery[:,sl]-center[sl])@p >= 0)
        q = (queries[:,sl]-center[sl])@p
        weights.append(q/np.maximum(1e-12,np.linalg.norm(q,axis=1,keepdims=True)))
    records = np.packbits(np.hstack(blocks),axis=1)
    assert records.shape==(len(gallery),64) and records.nbytes==64*len(gallery)
    signs = 2*np.unpackbits(records,axis=1).astype('f')-1
    return np.hstack(weights).astype(float) @ signs.T / 32


def evaluate(ds,ids,train,probes,cache,proj,flips):
    with Path(__file__).with_name('folds-'+ds+'.csv').open() as f:
        folds = {r['id']:int(r['fold']) for r in csv.DictReader(f)}
    groups = np.array([folds[i] for i in ids])
    gallery = np.stack([np.mean([cache[k,i][:flips].mean(0) for i in train],0) for k in ids])
    queries = np.stack([cache[k,i][:flips].mean(0) for k in ids for i in probes])
    truth = np.repeat(np.arange(len(ids)),len(probes))
    rows,results = [],[]
    meta = dict(dataset=ds,views=len(train),mirror=flips-1)
    for fold in range(5):
        cols = np.flatnonzero(groups!=fold)
        mask = groups[truth]!=fold
        s = score(gallery,queries,cols,proj)
        assert np.isfinite(s).all()
        cal = trials(s[mask][:,cols],np.searchsorted(cols,truth[mask]))
        held = trials(s[~mask],truth[~mask])
        for rule in RULES:
            raw,extra = fit(cal,rule)
            r = counts(held,rule,raw,extra)
            rows.append(dict(**meta,rule=rule,fold=fold,raw=raw,extra=extra,**r))
    for rule in RULES:
        sums = {key:sum(row[key] for row in rows if row['rule']==rule) for key in r}
        assert sums['probes']==len(truth) and sums['pairs']==len(truth)*(len(ids)-1)
        results.append(dict(**meta,rule=rule,**sums))
    print(meta,[(r['correct'],r['unknown'],r['false_pairs']) for r in results],flush=True)
    return rows,results


def run(root):
    engine = Engine()
    proj = [projection(dim) for dim in (384,768)]
    rows,results = [],[]
    for ds in ('chairs','sneakers'):
        data = inputs(root,ds)
        cache = {(k,i):features(engine,p) for k,paths in data.items() for i,p in paths.items()}
        for name,train,probes in TASKS:
            if ds!=name:
                continue
            for flips in (1,2):
                a,b = evaluate(ds,list(data),train,probes,cache,proj,flips)
                rows.extend(a)
                results.extend(b)
    save(root/'centered-folds.csv',rows)
    save(root/'centered-results.csv',results)


if __name__=='__main__':
    with threadpool_limits(1):
        run(Path(sys.argv[1]))
