"""Compare fixed and learned open-set confidence across cyclic galleries."""
from functools import lru_cache
from brand import sample,exposures,cutoff
from rotation import (np,datasets,matrix,logistic,score,transformed,subset,
                      ROOT,save,threadpool_limits)


def prepare(ref,d,z):
    x=matrix(ref,d,z)
    a={k:np.repeat(v[::2],2,axis=0) for k,v in d.items()}
    _,base,_,_=transformed(ref,a,subset(d,slice(1,None,2)),'role')
    code=np.frombuffer(base,'u1').reshape(-1,64)[:,:48]
    bits=np.unpackbits(code,axis=1)*2.-1
    return x,(1+bits@bits.T/384)/2


def winners(s,x,agree):
    n=s.shape[1]
    ids=(np.arange(n)[:,None]+np.arange(n))%n
    g,u=ids[:,:22],ids[:,22:]
    q=np.hstack([(2*g[:,:,None]+[0,1]).reshape(n,44),2*u+u%2])
    scores=s[q[:,:,None],g[:,None,:]]
    targets=g[np.arange(n)[:,None],scores.argmax(2)]
    right=targets==q//2
    assert not right[:,44:].any()
    known=np.arange(44)//2
    wrong=np.hstack([scores[:,:44][:,known[:,None]!=np.arange(22)],
                     scores[:,44:].reshape(n,-1)])
    a=np.sort(scores,axis=2)
    top=a[:,:,-1]
    gap=top-a[:,:,-2]
    rival=a[:,:,:-1]
    neighbors=np.sort(agree[targets[:,:,None],g[:,None,:]],axis=2)
    assert np.allclose(neighbors[:,:,-1],1)
    f=np.dstack([top,gap,x[q,targets],rival.mean(2),rival.std(2).clip(1e-6),
                 neighbors[:,:,-2],neighbors[:,:,:-1].mean(2)])
    return f,right,wrong


def run():
    panels=[(c,*prepare(ref,d,z)) for i,c,ref,d,z in datasets()]
    cats=sorted(set(c for c,*_ in panels))
    assert len(cats)==8
    m=[1/sum(k==c for k,*_ in panels) for c,*_ in panels]
    samples=[]
    for i,(c,x,a) in enumerate(panels):
        v,y,w=sample(x,a,a,'uniform')
        samples.append((c,v,y,w*m[i]))

    @lru_cache(None)
    def pair(excluded):
        train=[s for c,*s in samples if c not in excluded]
        return logistic(tuple(map(np.concatenate,zip(*train))),True)

    rows=[]
    modes=['sum','winner','context']
    for outer in cats:
        print(outer,flush=True)

        @lru_cache(None)
        def events(i,excluded):
            c,x,a=panels[i]
            assert c not in excluded
            s=score(x,pair(excluded|{c}))
            return winners(s,x,a)

        def predict(excluded,test):
            train=[]
            for i,(c,x,a) in enumerate(panels):
                if c in excluded:
                    continue
                f,right,_=events(i,excluded)
                n=len(f)
                w=np.full(right.shape,.5*m[i]/(n*(n-22)))
                w[:,:44]=.5*m[i]/(n*44)
                train.append((f.reshape(-1,12),right.ravel(),w.ravel()))
            v,y,w=map(np.concatenate,zip(*train))
            heads=[logistic((v[:,:k],y,w),True) for k in [8,12]]
            for i,(c,x,a) in enumerate(panels):
                if c!=test:
                    continue
                f,r,p=events(i,excluded-{test})
                values=[f[:,:,0]+.5*f[:,:,1]]+[score(f[:,:,:k],h) for k,h in zip([8,12],heads)]
                yield i,f,r,p,values

        raw=[]
        conf=[[] for _ in modes]
        for b in cats:
            if b==outer:
                continue
            for i,f,r,p,values in predict(frozenset([outer,b]),b):
                raw.append((p.ravel(),np.full(p.size,m[i]/p.size)))
                for bank,v in zip(conf,values):
                    u=v[:,44:].ravel()
                    bank.append((u,np.full(u.size,m[i]/u.size)))
        t=cutoff(raw,.008)
        gates=[cutoff(bank,.009) for bank in conf]
        for i,f,r,p,values in predict(frozenset([outer]),outer):
            for mode,v,h in zip(modes,values,gates):
                ok=(f[:,:,0]>=t)&(f[:,:,1]>0)&(v>=h)
                for j in range(len(r)):
                    a=ok[j,:44]
                    y=r[j,:44]
                    rows.append(dict(mode=mode,category=outer,panel=i,shift=j,t=t,h=h,
                                     correct=int(sum(y&a)),known=44,rank=int(sum(y)),
                                     wrong=int(sum(~y&a)),unknown=int(sum(ok[j,44:])),
                                     absent=len(r)-22,false_pairs=int(sum(p[j]>=t)),pairs=p.shape[1],
                                     raw_correct=int(sum(y&(f[j,:44,0]>=t)))))
        events.cache_clear()
    out=[]
    for mode in modes:
        for scope in ['first','all']:
            for cat in cats+['pooled']:
                block=[r for r in rows if r['mode']==mode and (scope=='all' or r['shift']==0)
                       and (cat=='pooled' or r['category']==cat)]
                row=dict(mode=mode,scope=scope,category=cat,shifts=len(block),
                         passes=sum(r['correct']>=.85*r['known'] and r['unknown']<.01*r['absent']
                                    and r['false_pairs']<.01*r['pairs'] for r in block))
                for k in list(block[0])[6:]:
                    row[k]=sum(r[k] for r in block)
                out.append(row)
                if cat=='pooled':
                    print(mode,scope,row['correct'],row['unknown'],row['false_pairs'],row['passes'],row['raw_correct'])
                    print([np.mean([a[k]/a[d] for a in out[-9:-1]]) for k,d in
                           [('correct','known'),('unknown','absent'),('false_pairs','pairs')]])
    save(ROOT/'context-shifts.csv',rows)
    save(ROOT/'context-summary.csv',out)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
