"""Pair scoring and retrospective gate bounds for the grouped ABO replay."""
import csv
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from abo_replay import inputs, extract, enroll, save, Engine
from board44 import decode
from calibration import TASKS, RULES, trials, fit, counts


def components(engine, view, gallery):
    a,b,h,c = view
    r = np.stack(gallery)
    signs = decode(r[:,:48])
    qa,qb = [x@p for x,p in zip((a,b),engine.proj)]
    d = (qa/np.abs(qa).sum()) @ signs[:,:256].T
    s = (qb/np.abs(qb).sum()) @ signs[:,256:].T
    z = np.unpackbits(r[:,48:60],axis=1).reshape(len(r),16,6)@(2.**np.arange(6))
    z /= np.linalg.norm(z,axis=1,keepdims=True)
    color = 1-np.sqrt(np.maximum(0,1-np.sqrt(h)@z.T))
    lo,hi = np.split(r[:,60:]/255,2,axis=1)
    penalty = -.5*np.abs(c-np.clip(c,lo,hi)).sum(1)
    original = engine.compare(view,gallery)
    correction = original - (.5*d+.25*s+.25*color+penalty)
    return np.stack([d,s,color,penalty,correction,original],axis=1)


def oracle(parts):
    # Tighten the raw cutoff to the weakest retained correct hit without
    # losing hits. For each unknown allowance use the weakest safe margin.
    bp = (sum(len(p) for _,_,p in parts)-1)//100
    bu = (sum(len(u[0]) for _,u,_ in parts)-1)//100
    best = {(0,0):0}
    for known,unknown,pairs in parts:
        t,g,c,good = known
        ut,ug,uc,_ = unknown
        options = {(0,0):0}
        for threshold in np.unique(t[good]):
            fp = int((pairs>=threshold).sum())
            if fp>bp:
                continue
            for margin,neg in [(g,ug),(c,uc)]:
                neg = np.sort(neg[(ut>=threshold)&(ug>0)])[::-1]
                for k in range(min(len(neg),bu)+1):
                    extra = np.nextafter(neg[k],np.inf) if k<len(neg) else 0
                    fa = int((neg>=extra).sum())
                    hits = int((good&(t>=threshold)&(margin>=extra)).sum())
                    options[fp,fa] = max(options.get((fp,fa),0),hits)
        nxt = {}
        for (p,u),hits in best.items():
            for (a,b),more in options.items():
                key = p+a,u+b
                if key[0]<=bp and key[1]<=bu:
                    nxt[key] = max(nxt.get(key,0),hits+more)
        best = nxt
    return max(best.values())


def run_task(engine,root,ds,train,probes,feature_fn=components,models=None):
    data = inputs(root,ds)
    gallery = []
    for paths in data.values():
        views = [extract(engine,paths[i]) for i in train]
        gallery.append(enroll(engine,views*(4//len(train)),'original'))
        del views
    assert np.stack(gallery).nbytes==len(data)*64
    x = np.stack([feature_fn(engine,extract(engine,paths[i])[0][0],gallery)
                  for paths in data.values() for i in probes])
    with Path(__file__).with_name('folds-'+ds+'.csv').open() as f:
        folds = {r['id']:int(r['fold']) for r in csv.DictReader(f)}
    group = np.array([folds[k] for k in data])
    truth = np.repeat(np.arange(len(data)),len(probes))
    labels = truth[:,None]==np.arange(len(data))
    rows,results = [],[]
    for name,width in models or [('original',0),('two',2),('five',5)]:
        held = []
        meta = dict(dataset=ds,views=len(train),model=name)
        for fold in range(5):
            mask = group[truth]!=fold
            cols = np.flatnonzero(group!=fold)
            if width:
                pairs = mask[:,None] & (group!=fold)[None,:]
                features = x[:,:,:width]
                scaler = StandardScaler().fit(features[pairs])
                model = LogisticRegression(C=1,class_weight='balanced',random_state=2026,max_iter=2000)
                model.fit(scaler.transform(features[pairs]),labels[pairs])
                s = model.decision_function(scaler.transform(features.reshape(-1,width))).reshape(labels.shape)
            else:
                s = x[:,:,-1]
            assert np.isfinite(s).all()
            cal = trials(s[mask][:,cols],np.searchsorted(cols,truth[mask]))
            held.append(trials(s[~mask],truth[~mask]))
            for rule in RULES:
                raw,extra = fit(cal,rule)
                r = counts(held[-1],rule,raw,extra)
                rows.append(dict(**meta,rule=rule,fold=fold,raw=raw,extra=extra,**r))
        bound = oracle(held)
        rank = sum(int(p[0][3].sum()) for p in held)
        for rule in RULES:
            sums = {key:sum(row[key] for row in rows if row['rule']==rule and row['model']==name) for key in r}
            assert sums['probes']==len(truth) and sums['pairs']==len(truth)*(len(data)-1)
            assert sums['correct']<=rank
            if 100*sums['unknown']<sums['probes'] and 100*sums['false_pairs']<sums['pairs']:
                assert sums['correct']<=bound
            results.append(dict(**meta,rule=rule,**sums,rank_hits=rank,hindsight_bound=bound))
        print(meta,rank,bound,[(a['correct'],a['unknown'],a['false_pairs']) for a in results[-4:]],flush=True)
    return rows,results


if __name__=='__main__':
    with threadpool_limits(1):
        root = Path(sys.argv[1])
        engine = Engine()
        rows,results = [],[]
        for task in TASKS:
            a,b = run_task(engine,root,*task)
            rows.extend(a)
            results.extend(b)
        save(root/'pairwise-folds.csv',rows)
        save(root/'pairwise-results.csv',results)
