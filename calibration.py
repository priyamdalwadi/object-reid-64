"""Grouped calibration for 64-byte records. Run in CameraLab."""
import csv
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from abo_replay import Engine, inputs, extract, enroll, save

TASKS = [('chairs',[0],[90,270]), ('chairs',[0,20,50,70],[160]),
         ('sneakers',[0],[1,2,3,4]), ('sneakers',[0,1,2,3],[4])]
RULES = ('raw','gap','cohort','joint')


def floor_for(values, n):
    # Max allowed errors strictly below one percent, including exact ties.
    k = (n-1)//100
    return np.nextafter(np.sort(values)[-1-k], np.inf) if len(values)>k else -np.inf


def stats(scores, truth):
    order = np.argsort(scores, axis=1)
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    top = sorted_scores[:, -1]
    gap = top - sorted_scores[:, -2]
    cohort = top - sorted_scores[:, :-1].mean(1)
    correct = (order[:, -1] == truth) & (gap>0)
    return top, gap, cohort, correct


def trials(scores, truth):
    wrong = scores[np.arange(scores.shape[1]) != truth[:,None]].reshape(len(truth), -1)
    return stats(scores, truth), stats(wrong, -1), wrong.ravel()


def counts(data, rule, raw, extra):
    known, unknown, pairs = data
    def accepts(row):
        t,g,c,_ = row
        return (t>=raw) & (g>0) & ((c if rule=='cohort' else g)>=extra)
    return dict(correct=int((accepts(known)&known[3]).sum()),
                wrong_id=int((accepts(known)&~known[3]).sum()),
                unknown=int(accepts(unknown).sum()), probes=len(known[0]),
                false_pairs=int((pairs>=raw).sum()), pairs=len(pairs))


def fit(data, rule):
    _, (t,g,c,_), pairs = data
    low = floor_for(pairs, len(pairs))
    options = [low]
    if rule=='raw':
        options = [max(low, floor_for(t[g>0],len(t)))]
    if rule=='joint':
        options.extend(np.nextafter(np.unique(t[t>=low]),np.inf))
    def choose(raw):
        values = (c if rule=='cohort' else g)[(t>=raw)&(g>0)]
        extra = 0 if rule=='raw' else max(0, floor_for(values,len(t)))
        r = counts(data,rule,raw,extra)
        assert 100*r['unknown'] < r['probes'] and 100*r['false_pairs'] < r['pairs']
        return -r['correct'],r['unknown'],raw,extra
    return min(map(choose,options))[2:]


def test(ds, n, ids, scores, truth, rules=RULES):
    with Path(__file__).with_name('folds-'+ds+'.csv').open() as f:
        folds = {r['id']:int(r['fold']) for r in csv.DictReader(f)}
    assert set(ids)==set(folds) and np.isfinite(scores).all()
    groups = np.array([folds[i] for i in ids])
    fitted, totals = [], []
    full = trials(scores,truth)
    oracle = floor_for(full[2], len(full[2]))
    ceiling = int(((full[0][0]>=oracle)&full[0][3]).sum())
    for rule in rules:
        meta = dict(dataset=ds,views=n,rule=rule)
        parts = []
        for fold in range(5):
            cols = np.flatnonzero(groups!=fold)
            mask = groups[truth]!=fold
            train = trials(scores[mask][:,cols],np.searchsorted(cols,truth[mask]))
            raw,extra = fit(train,rule)
            result = counts(trials(scores[~mask],truth[~mask]),rule,raw,extra)
            fitted.append(dict(**meta,fold=fold,raw=raw,extra=extra,**result))
            parts.append(result)
        sums = {k:sum(p[k] for p in parts) for k in parts[0]}
        assert sums['probes']==len(truth) and sums['pairs']==full[2].size
        totals.append(dict(**meta,**sums,global_ceiling=ceiling))
    return fitted,totals


def original(engine, root, ds, train, probes):
    data = inputs(root,ds)
    gallery = []
    for paths in data.values():
        views = [extract(engine,paths[i]) for i in train]
        gallery.append(enroll(engine,views*(4//len(train)),'original'))
        del views
    assert np.stack(gallery).nbytes==64*len(data)
    scores = np.stack([engine.compare(extract(engine,p)[0][0],gallery)
                       for paths in data.values() for p in (paths[i] for i in probes)])
    truth = np.repeat(np.arange(len(data)),len(probes))
    return list(data),scores,truth


def run(root, producer=original, name='calibration'):
    engine = Engine()
    folds, totals = [], []
    for ds,train,probes in TASKS:
        ids,scores,truth = producer(engine,root,ds,train,probes)
        rows,summary = test(ds,len(train),ids,scores,truth)
        folds.extend(rows)
        totals.extend(summary)
        print(ds,len(train),[(s['correct'],s['unknown'],s['false_pairs']) for s in summary],
              'ceiling',summary[0]['global_ceiling'],flush=True)
    save(root/(name+'-folds.csv'),folds)
    save(root/(name+'-results.csv'),totals)


if __name__=='__main__':
    with threadpool_limits(1):
        run(Path(sys.argv[1]))
