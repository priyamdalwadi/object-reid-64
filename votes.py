from functools import lru_cache
from reconstruct import (setup,np,BASE,ROOT,NEW,csv,normalize,perf_counter,save,threadpool_limits)
from rivals import train,truth,labels
from adapt_reference import logistic,score
from calibration import floor_for


def margins(s,j):
    z=s.copy()
    i=np.arange(len(j))
    z[i,j]=-np.inf
    return s[i,j]-z.max(1)


def prepare():
    data={}
    elapsed=0.
    probes=0
    for _,cat,_,_,m,q,blob,x in setup():
        start=perf_counter()
        rng=np.random.default_rng(2026)
        signs=np.unpackbits(np.frombuffer(blob,'u1').reshape(-1,64)[:,:48],axis=1).astype(float)*2-1
        blocks=[]
        replicates=[]
        for k,lo,hi in [('low',0,256),('sig',256,384)]:
            a=(normalize(q[k]-m[k+'_mean'])@m[k+'_proj']).astype(float)
            b=signs[:,lo:hi]
            for j in range(0,hi-lo,64):
                blocks.append(normalize(a[:,j:j+64])@b[:,j:j+64].T/8)
            rr=[]
            for _ in range(32):
                keep=rng.choice(hi-lo,3*(hi-lo)//4,replace=False)
                rr.append(normalize(a[:,keep])@b[:,keep].T/np.sqrt(len(keep)))
            replicates.append(np.stack(rr,axis=2))
        data.setdefault(cat,[]).append((x,np.stack(blocks,axis=2),np.stack(replicates,axis=3)))
        elapsed+=perf_counter()-start
        probes+=len(x)
    print('batched CPU seconds for blocks and masks',elapsed,'queries',probes,flush=True)
    return data


def models(data):
    @lru_cache(None)
    def pair(cats):
        rows=[]
        for c in cats:
            for x,_,_ in data[c]:
                y=truth(x)
                w=np.full(y.shape,.25/((len(x)-44)*22))
                w[:44]=.25/(44*21)
                w[y]=.5/44
                rows.append((x.reshape(-1,6),y.ravel(),w.ravel()/len(data[c])))
        return logistic(tuple(map(np.concatenate,zip(*rows))),True)

    @lru_cache(None)
    def features(cats,c):
        assert c not in cats
        m=pair(cats)
        out=[]
        for x,blocks,rr in data[c]:
            s=score(x,m)
            j=s.argmax(1)
            i=np.arange(len(s))
            other=s[np.arange(22)!=j[:,None]].reshape(len(s),21)
            med=np.median(other,1)
            scale=np.maximum(.1,1.4826*np.median(abs(other-med[:,None]),1))
            a=s[i,j]
            gap=margins(s,j)
            votes=margins(blocks,j)>0
            perturb=rr@m[0][:2]+(x[:,:,2:]@m[0][2:]+m[1])[:,:,None]
            lead=margins(perturb,j)
            v=np.column_stack([a,gap,votes[:,:4].mean(1),votes[:,4:].mean(1),
                               (margins(x[:,:,:2],j)>0).mean(1),
                               margins(-x[:,:,2:].mean(2),j)>0,(a-med)/scale,
                               (lead>0).mean(1),lead.mean(1),lead.std(1)])
            out.append((v,labels(x,s)&(gap>0),s[~truth(x)]))
        return out

    selections={'top_gap':[0,1],'consensus':list(range(7)),
                'perturb':[0,1,7,8,9],'combined':list(range(10))}

    @lru_cache(None)
    def heads(cats):
        samples=[]
        for c in cats:
            rows=features(tuple(k for k in cats if k!=c),c)
            v,y=map(np.concatenate,zip(*[(v,y) for v,y,p in rows]))
            w=np.where(y,.5/y.sum(),.5/(~y).sum())
            samples.append((v,y,w))
        return [(idx,train([(v[:,idx],y,w) for v,y,w in samples],.1)) for idx in selections.values()]

    def predict(cats,c):
        out=[]
        for v,y,p in features(cats,c):
            z=np.column_stack([v[:,0]+.5*v[:,1],*[f(v[:,idx]) for idx,f in heads(cats)]])
            out.append((v[:,0],v[:,1],y,p,z,np.arange(len(v))<44))
        return out

    for c in data:
        tr=tuple(sorted(set(data)-{c}))
        inner=sum([predict(tuple(k for k in tr if k!=v),v) for v in tr],[])
        yield c,tuple(map(np.concatenate,zip(*inner))),tuple(map(np.concatenate,zip(*predict(tr,c))))


def run():
    data=prepare()
    splits=list(models(data))
    prior={r['category']:r for r in csv.DictReader((BASE/'roles.csv').open())
           if r['mode']=='role' and r['h']=='0.5'}
    out=[]
    for j,name in enumerate(['half','top_gap','consensus','perturb','combined','floor_only']):
        pools={'first_six':[],'last_four':[],'pooled':[]}
        for c,(_,_,_,pairs,inner,known),(a,b,right,p,z,k) in splits:
            t=floor_for(pairs,(len(pairs)+4)//5)
            g=floor_for(inner[~known,j],sum(~known)) if j<5 else -np.inf
            accept=(a>=t)&(b>0)
            if j<5:
                accept &= z[:,j]>=g
            ok=accept[k]&right[k]
            r=dict(correct=int(ok.sum()),wrong=int((accept&k&~right).sum()),rank=int(right.sum()),
                   both=int(ok.reshape(-1,2).all(1).sum()),plus=int(ok[::2].sum()),minus=int(ok[1::2].sum()),
                   known=int(k.sum()),unknown=int(accept[~k].sum()),absent=int(sum(~k)),
                   false_pairs=int((p>=t).sum()),pairs=len(p))
            if j==0:
                assert all(int(prior[c][key])==value for key,value in r.items())
            out.append(dict(mode=name,category=c,t=t,g=g,**r))
            pools['last_four' if c in NEW else 'first_six'].append(r)
            pools['pooled'].append(r)
        for label,parts in pools.items():
            agg={k:sum(a[k] for a in parts) for k in r}
            out.append(dict(mode=name,category=label,t='',g='',**agg))
            if label=='pooled':
                print(name,agg)
    save(ROOT/'votes.csv',out)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
