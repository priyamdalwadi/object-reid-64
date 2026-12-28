"""Evaluate all predeclared arms without learning from evaluation images."""
import csv
import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from calibration import test,save
from vehicle_nive import evaluate,Engine,unit
from learned_codecs import whiten,transforms,similarities


def features(cache,name):
    if name=='DINO-SigLIP':
        return unit(np.hstack([cache['a'],cache['b']]))
    if name=='class':
        return unit(cache['d2'][:,:384])
    return unit(cache[name])


def original(engine,data,n):
    views = list(zip(*(data[k] for k in ('a','b','h','c'))))
    gallery = [engine.pack([v]*4) for v in views[:n]]
    assert np.stack(gallery).nbytes==64*n
    return np.stack([engine.compare(v,gallery) for v in views[n:]])


def summarize(ds,n,data,matrices,meta,gates):
    assert all(np.isfinite(s).all() for s in matrices)
    if ds=='vehicles':
        train,s = matrices
        cutoff = evaluate('method',train,n)['cutoff']
        r = evaluate('method',s,n,cutoff)
        gates.append(dict(**meta,fold='train',cutoff=cutoff))
        correct,wrong,fa,fp,pairs = [r[k] for k in ('correct','wrong','false_accept','false_pairs','pairs')]
        truth = np.arange(n)
        s = s[:n]
    else:
        s, = matrices
        truth = np.repeat(np.arange(n),len(s)//n)
        rows,summary = test(ds,1,data['groups'],s.astype(float),truth,rules=('raw',))
        for row in rows:
            gates.append(dict(**meta,fold=row['fold'],cutoff=row['raw']))
        correct,wrong,fa,fp,pairs = [summary[0][k] for k in ('correct','wrong_id','unknown','false_pairs','pairs')]
    ties = (s==s.max(1,keepdims=True)).sum(1)>1
    rank = ((s.argmax(1)==truth)&~ties).sum()
    assert correct<=rank and correct+wrong<=len(truth)
    return dict(**meta,probes=len(truth),rank1=rank,ties=ties.sum(),correct=correct,
                wrong=wrong,unknown_accept=fa,false_pairs=fp,pairs=pairs)


def run(root,bank):
    def load(name):
        with np.load(root/(name+'.npz')) as z:
            return dict(z)
    train = load(bank)
    vehicle = bank=='vehiclefit'
    datasets = {'vehicles':300} if vehicle else {'chairs':22,'sneakers':60}
    data = {ds:load(ds) for ds in datasets}
    assert len(train['groups'])==(1236 if vehicle else 1200)
    engine = Engine()
    basecost = sum(u.nbytes+v.nbytes for u,v in engine.refs)+sum(p.nbytes for p in engine.proj)
    results,gates = [],[]
    def add(ds,feature,adapt,method,scores,size,shared,rank=0):
        meta = dict(dataset=ds,feature=feature,adapt=adapt,codec=method,
                    record_bytes=size,shared_bytes=shared,fit_rank=rank or '')
        results.append(summarize(ds,datasets[ds],data[ds],scores,meta,gates))
    for ds,n in datasets.items():
        d = data[ds]
        assert not set(d['sha'])&set(train['sha'])
        assert len(set(d['sha']))==len(d['sha'])
        assert np.isfinite(d['d2']).all()
        idx = np.array_split(np.arange(len(d['a'])),2 if vehicle else 1)
        scores = [original(engine,{k:d[k][i] for k in ('a','b','h','c')},n) for i in idx]
        add(ds,'DINO-SigLIP','plain','original',scores,64,basecost)
        cls = features(d,'class')
        add(ds,'d2-class','plain','float',[cls[i[n:]]@cls[i[:n]].T for i in idx],1536,0)
    del engine
    for feature in ['DINO-SigLIP','d2']+(['osnet'] if vehicle else []):
        raw = features(train,feature)
        for adapt in ('plain','whiten'):
            print(bank,feature,adapt,flush=True)
            if adapt=='whiten':
                mean,w = whiten(raw,train['groups'],train['labels'])
                cost = mean.nbytes+w.nbytes
                def apply(z):
                    return unit((z-mean)@w)
            else:
                cost = 0
                def apply(z):
                    return z
            x = {ds:np.split(apply(features(d,feature)),2 if vehicle else 1) for ds,d in data.items()}
            for name,mu,p,centers,space,rank in transforms(apply(raw)):
                for ds,n in datasets.items():
                    scores = {}
                    for chunk in x[ds]:
                        for method,s,size in similarities(chunk,n,name,mu,p,centers):
                            scores.setdefault(method,[]).append(s)
                    for method,group in scores.items():
                        add(ds,feature,adapt,method,group,size,cost+space,rank)
                if rank:
                    print('centered rank',rank,flush=True)
            save(root/(bank+'-results.csv'),results)
            save(root/(bank+'-gates.csv'),gates)


if __name__=='__main__':
    with threadpool_limits(2):
        run(Path(sys.argv[1]),sys.argv[2])
