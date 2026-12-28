from square_score import (np,ROOT,save,threadpool_limits,datasets,profiles,
                          simulate,report,verify,groups,make)
from hue import gates,truth,score,logistic,lru_cache,shifts


def adjusted(x,model,aspect,alpha):
    s=score(x,model)
    change=alpha*np.log2(aspect/1.5).clip(0,2)
    out=s+change[:,None]
    assert np.array_equal(s.argsort(1),out.argsort(1))
    gaps=np.diff(np.sort(s,axis=1))
    changed=np.diff(np.sort(out,axis=1))
    assert np.allclose(gaps,changed,atol=1e-12,rtol=0)
    assert np.array_equal(gaps==0,changed==0)
    return out


def folds(panels,alpha):
    train={}
    for i,c,x,a in panels:
        u=np.arange(22,x.shape[1])
        ix=np.r_[np.arange(44),2*u+u%2]
        train.setdefault(c,[]).append((x[ix,:22],a[ix]))

    @lru_cache(None)
    def fit(cats):
        samples=[]
        for c in cats:
            for x,a in train[c]:
                y=truth(x)
                w=np.full(y.shape,.25/((len(x)-44)*22))
                w[:44]=.25/(44*21)
                w[y]=.5/44
                samples.append((x.reshape(-1,x.shape[2]),y.ravel(),w.ravel()/len(train[c])))
        return logistic(tuple(map(np.concatenate,zip(*samples))),True)

    for c in train:
        tr=tuple(sorted(set(train)-{c}))
        inner=[]
        for b in tr:
            head=fit(tuple(k for k in tr if k!=b))
            for x,a in train[b]:
                s=adjusted(x,head,a,alpha)
                inner.append((s[:44],s[44:]))
        t,h=gates(inner,.5)
        for i,k,x,a in panels:
            if k==c:
                yield i,c,adjusted(x,fit(tr),a,alpha),t,h,a


def run():
    cache=np.load(ROOT/'square-input.npz')
    geom=np.load(ROOT/'studio.npz')
    colors=np.load(ROOT/'signed.npz')
    panels=[]
    for i,c,ref,d,z in datasets():
        p=profiles(z,colors['arr_'+str(i)])
        x,_=make('original',ref,d,p,geom['arr_'+str(i)],cache,i)
        a=cache['aspect'+str(i)][1:-48:2].copy()
        a[cache['fallback'+str(i)][1:-48:2]>0]=1
        panels.append((i,c,x,a))
    summary=[]
    strata=[]
    details=[]
    base={}
    for alpha in [0,.25,.5,1]:
        mode='alpha'+str(alpha)
        rows=[]
        for i,c,s,t,h,a in folds(panels,alpha):
            rr,_,_=simulate(s,i,c,t,h)
            part=groups(mode,i,c,s,t,h,a)
            change=np.zeros((3,4),int)
            tags=np.digitize(a,[1.5,3])
            for j,(g,u,m,n) in enumerate(shifts(s)):
                values=np.vstack([m,n])
                left,right=np.sort(values,1)[:,-2:].T
                ok=(right>left)&(right>=t)&(right+.5*(right-left)>=h)
                ok[:44]&=m.argmax(1)==np.arange(44)//2
                if alpha==0:
                    base[i,j]=ok
                old=base[i,j]
                ix=np.r_[(2*g[:,None]+[0,1]).ravel(),2*u+u%2]
                for d,which in enumerate([ok&~old,old&~ok]):
                    for b,sl in enumerate([slice(0,44),slice(44,None)]):
                        change[:,2*b+d]+=np.bincount(tags[ix[sl]][which[sl]],minlength=3)
            for r,(gain,loss,added,removed) in zip(part,change):
                r.update(gain=gain,loss=loss,added=added,removed=removed)
            for key in ['known','correct','unknown','absent','false_pairs','pairs']:
                assert sum(r[key] for r in rr)==sum(r[key] for r in part)
            strata.extend(part)
            rows.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
        out=report(rows)
        if alpha==0:
            verify(out,'shape_clean','studio-summary.csv')
        summary.extend(out)
        details.extend(rows)
    for name,data in [('summary',summary),('strata',strata),('shifts',details)]:
        save(ROOT/('aspect-'+name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
