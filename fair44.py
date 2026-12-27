"""Frozen RGB comparison with separately labelled descriptive test cutoffs."""
import numpy as np
from matched43 import (read,save,codec,scores,hybrid_rgb,dataset,records,matcher,
                       NEW,ORDER,features,aloi,measurements,ROOT,boundary,decisions,ANGLES,SPLITS)
from transfer27 import A,B

SEEDS=list(range(2026,2031))
CAPS=[.001,.005,.01]
PAIRS=[(NEW.index(int(r['a'])),NEW.index(int(r['b']))) for r in read('screen41')]
DIRECTIONS=[(i,j) for a,b in PAIRS for i,j in [(a,b),(b,a)]]

def methods(rgb,ids,cues,seed):
    q,h,rec,blank,_=records(ids,cues,seed)
    assert not blank.any()
    yield 'hybrid-orthogonal',np.stack([m for _,m in matcher(q,h,rec,cues,blank,seed)]).astype(float)
    for method in ['hamming','independent','pq']:
        q,g=codec(rgb,114,method,False,seed)
        yield method,scores(q[114:],g[114:],method)
        if method!='hamming':
            q,g=codec(rgb,114,method,True,seed)
            yield 'hybrid-'+method,hybrid_rgb(q,g,h,rec,cues,blank)

def cells(s):
    for d,m in zip(ANGLES,s):
        for off in (0,20,40):
            for j,pool in enumerate(SPLITS):
                yield (d,off//20,j),pool+off,decisions(m,pool+off)

def measure(s,seed,name):
    assert np.isfinite(s).all()
    t=boundary([s[:,:,i:i+20,i:i+20] for i in (0,20)],.005,False)
    s=s[:,:,40:,40:]
    cuts=[t]+[-np.inf]*3
    for _,_,(_,_,a) in cells(s):
        for k,cap in enumerate(CAPS,1):
            n=int(np.ceil(cap*a.size))
            cuts[k]=max(cuts[k],np.nextafter(np.partition(a,-n)[-n],np.inf))
    totals=np.zeros((4,3),int)
    hits=np.zeros((4,60),int)
    mult=np.zeros(60,int)
    actual=[]
    for (d,group,j),pool,vals in cells(s):
        for k,cut in enumerate(cuts):
            counts=[int((v>=cut).sum()) for v in vals]
            if k==0:actual.append(counts)
            totals[k,1:]=np.maximum(totals[k,1:],counts[1:])
            if d==160:
                totals[k,0]+=counts[0]
                y=(vals[0]>=cut).reshape(2,72,66).sum(1).ravel()
                hits[k]+=np.bincount(pool[np.r_[A,B]],weights=y,minlength=60).astype(int)
                if k==0:mult[pool]+=72*11
    assert np.all(mult==2376) and np.array_equal(hits.sum(1),totals[:,0])
    directed=[]
    for m in s:
        for i,j in DIRECTIONS:
            a,b=m[:,i,i],m[:,i,j]
            directed.append([int(((a>=t)&(a>b)).sum()),int((b>=t).sum())])
    if seed==2026:
        for file,keys,observed in [('matched43',['correct','wrong','false_accept'],actual),
                                    ('matched43-pairs',['correct','direct_false'],directed)]:
            expected=[[int(r[key]) for key in keys] for r in read(file)
                      if r['method']==name and r.get('track','RGB')=='RGB']
            assert expected==observed,(name,file)
    results=[]
    err=[]
    m=s[ANGLES.index(160)]
    for k,cut in enumerate(cuts):
        correct,wrong,fa=totals[k]
        e=np.array([(m[:,i,j]>=cut).sum() for i,j in DIRECTIONS]).reshape(10,2).sum(1)
        err.append(e/144)
        if k:assert fa/47520<CAPS[k-1]
        results.append(dict(seed=seed,method=name,policy=['calibration','test_001','test_005','test_010'][k],
                cutoff=cut,recognition=correct/142560,max_wrong=wrong/9504,max_FA=fa/47520,
                pair_errors=e.sum(),pair_FA=e.sum()/1440))
    return results,hits/mult,np.array(err)

def bootstrap(clusters):
    rng=np.random.default_rng(44)
    obj=np.concatenate([rng.integers(i,i+20,(5000,20)) for i in (0,20,40)],1)
    pairs=rng.integers(0,10,(5000,10))
    output=[]
    for policy in ['calibration','test_001','test_005','test_010']:
        k=['calibration','test_001','test_005','test_010'].index(policy)
        for metric,draws,index in [('recognition',obj,0),('pair_FA',pairs,1)]:
            values={name:np.stack([a[index][k] for a in runs]) for name,runs in clusters.items()}
            for name,x in values.items():
                for contrast in [False,True]:
                    if contrast and name=='hybrid-orthogonal':continue
                    v=values['hybrid-orthogonal']-x if contrast else x
                    avg=v.mean(0)
                    lo,hi=np.quantile(avg[draws].mean(1),[.025,.975])
                    output.append(dict(policy=policy,metric=metric,method=name,
                           estimate='orthogonal_minus_method' if contrast else 'absolute',
                           mean=v.mean(),lo=lo,hi=hi,seed_min=v.mean(1).min(),seed_max=v.mean(1).max()))
    save('v2/intervals',output)

def main():
    bank,_=dataset()
    ids=ORDER[:100]+NEW
    rgb=[np.concatenate([a,b]) for a,b in zip(bank[:2],features(ids)[:2])]
    cues=measurements(np.concatenate([np.load(ROOT/'cue39.npy')[60:100],np.load(ROOT/'cue41.npy')]),'top')
    rows=[]
    clusters={}
    for seed in SEEDS:
        for method,s in methods(rgb,ids[60:],cues,seed):
            data,h,e=measure(s,seed,method)
            rows.extend(data)
            clusters.setdefault(method,[]).append((h,e))
            print(seed,method,flush=True)
    save('v2/operating',rows)
    bootstrap(clusters)
if __name__=='__main__':
    with aloi.threadpool_limits(1):main()
