"""Metadata-assisted NiVe diagnostic. Run after learned_features.py."""
import csv
from pathlib import Path
from zipfile import ZipFile
import sys
import hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from vehicle_nive import select,unit,evaluate,save
from learned_codecs import whiten,learn_pq,similarities


def bias(x,ids,prefix):
    residuals = {}
    for key in np.unique(ids):
        means = {p:x[(ids==key)&(prefix==p)].mean(0) for p in np.unique(prefix[ids==key])}
        center = np.mean(list(means.values()),0)
        for p,v in means.items():
            residuals.setdefault(p,[]).append(v-center)
    return {p:np.mean(v,0) for p,v in residuals.items()}


def enrichment(s,prefix):
    allowed = np.arange(600)[:,None]!=np.arange(300)
    same = prefix[300:,None]==prefix[None,:300]
    maxima = np.where(allowed,s,-np.inf).max(1,keepdims=True)
    best = allowed & (s==maxima)
    share = lambda m: (m&same).sum(1)/m.sum(1)
    known,unknown = np.split(share(best),2)
    a,b = np.split(share(allowed),2)
    return dict(known_share=a.mean(),known_top=known.mean(),unknown_share=b.mean(),unknown_top=unknown.mean())


def run(root):
    with np.load(root/'vehiclefit.npz') as f:
        raw,ids,labels = unit(f['osnet']),f['groups'],f['labels']
    with np.load(root/'vehicles.npz') as f:
        data,sha = unit(f['osnet']),f['sha']
    with ZipFile('vehicles/nive-verified.zip') as z:
        paths = select(z,False,False,300)[1]+select(z,True,False,300)[1]
        assert [hashlib.sha256(z.read(p)).hexdigest() for p in paths]==sha.tolist()
    prefixes = np.array([p.split('/')[-1].split('_')[0] for p in paths])
    table = bias(raw,ids,labels)
    rows = []
    with (root/'vehiclefit-results.csv').open() as f:
        previous = {(r['adapt'],r['codec']):r for r in csv.DictReader(f) if r['feature']=='osnet'}
    for adjust in [False,True]:
        def fix(v,p):
            if not adjust:
                return v
            return unit(v-np.stack([table.get(k,np.zeros_like(v[0])) for k in p]))
        train,target = fix(raw,labels),fix(data,prefixes)
        for adapt in ['plain','whiten']:
            x,y = train,target
            shared = sum(b.nbytes for b in table.values()) if adjust else 0
            if adapt=='whiten':
                m,w = whiten(x,ids,labels)
                x,y = unit((x-m)@w),unit((y-m)@w)
                shared += m.nbytes+w.nbytes
            proj = np.random.default_rng(2026).normal(size=(512,512)).astype('f')
            mu = x.mean(0)
            pq = learn_pq(x-mu)
            for args in [('float',None,None,None),('random',None,proj,None),('PQ',mu,None,pq)]:
                cal,test = [list(similarities(chunk,300,*args)) for chunk in np.split(y,2)]
                for (method,s,size),(_,t,_) in zip(cal,test):
                    cut = evaluate(method,s,300)['cutoff']
                    row = evaluate(method,t,300,cut)
                    row['record_bytes'] = size
                    if not adjust:
                        old = previous[adapt,method]
                        assert all(int(row[k])==int(old[k]) for k in ['rank1','correct','false_pairs'])
                        assert int(row['false_accept'])==int(old['unknown_accept'])
                    rows.append(dict(adjust=adjust,adapt=adapt,shared_bytes=shared+sum(
                        a.nbytes for a in args[1:] if a is not None),**row,**enrichment(t,prefixes[900:])))
                    print(adjust,adapt,method,row['rank1'],row['correct'],row['false_accept'],
                          round(rows[-1]['unknown_top'],3))
    save(root/'camera-bias.csv',rows)


if __name__=='__main__':
    with threadpool_limits(2):
        run(Path(sys.argv[1]))
