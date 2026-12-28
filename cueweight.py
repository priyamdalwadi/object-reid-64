"""Separate calibrated evidence and retrospective ceilings for each cue weight."""
from bitloss import inputs,diagnostic
from nuisance import np,ROOT,save,threadpool_limits,verify,simulate,report
from hue import truth,logistic,gates,score,lru_cache,shifts


def rescale(head,weight):
    if weight==1:
        return head
    coef,offset,scale=head
    tuned=coef.copy()
    tuned[:2]*=weight
    return tuned,offset+(coef-tuned)@scale.mean_,scale


def parts(panels,weight):
    train={}
    for i,c,x in panels:
        u=np.arange(22,x.shape[1])
        train.setdefault(c,[]).append(x[np.r_[np.arange(44),2*u+u%2],:22])

    @lru_cache(None)
    def fit(cats):
        samples=[]
        for c in cats:
            for x in train[c]:
                y=truth(x)
                w=np.full(y.shape,.25/((len(x)-44)*22))
                w[:44]=.25/(44*21)
                w[y]=.5/44
                samples.append((x.reshape(-1,x.shape[2]),y.ravel(),w.ravel()/len(train[c])))
        head=logistic(tuple(map(np.concatenate,zip(*samples))),True)
        new=rescale(head,weight)
        assert np.isclose(score(head[2].mean_,head),score(head[2].mean_,new))
        return new

    for c in train:
        tr=tuple(sorted(set(train)-{c}))
        inner=[]
        for b in tr:
            head=fit(tuple(k for k in tr if k!=b))
            for x in train[b]:
                s=score(x,head)
                inner.append((s[:44],s[44:]))
        t,h=gates(inner,.5)
        for i,k,x in panels:
            if k==c:
                yield i,c,score(x,fit(tr)),t,h


def run():
    bank=list(inputs())
    out=[]
    audit=[]
    limits=[]
    detail=[]
    for mode,cols,weight in [('joint',slice(None),1),('neural',slice(2),1),
                             ('profile',slice(2,None),1),('half',slice(None),.5),
                             ('double',slice(None),2),('four',slice(None),4)]:
        panels=[(i,c,x[:,:,cols].copy()) for i,c,aux,f,x in bank]
        folds=list(parts(panels,weight))
        rows=[]
        for i,c,s,t,h in folds:
            rr,_,_=simulate(s,i,c,t,h)
            rows.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
            a,b=map(np.vstack,zip(*[(a,b) for g,u,a,b in shifts(s)]))
            mate=a[np.arange(len(a)),np.arange(len(a))%44//2]
            for role,z in [('mate',mate),('known_top',a.max(1)),('unknown_top',b.max(1))]:
                vals=np.percentile(z,[1,10,50,90,99])
                audit.append(dict(mode=mode,panel=i,category=c,role=role,t=t,h=h,
                                  p01=vals[0],p10=vals[1],p50=vals[2],p90=vals[3],p99=vals[4]))
        counts=report(rows)
        if mode=='joint':
            verify(counts,'shape_clean','studio-summary.csv')
        out.extend(counts)
        detail.extend(rows)
        for first in [True,False]:
            d=diagnostic(folds,first)
            limits.append(dict(mode=mode,scope='first' if first else 'all',**d))
            print('hindsight',mode,d['correct'],flush=True)
    for name,data in [('summary',out),('scores',audit),('hindsight',limits),('shifts',detail)]:
        save(ROOT/('cueweight-'+name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
