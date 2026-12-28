from signed import (channels,report,np,BASE,csv,ROOT,save,datasets,logistic,
                    score,simulate,threadpool_limits,lru_cache)
from rotation import gates,truth,shifts


def fit_scores(panels):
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
        return logistic(tuple(map(np.concatenate,zip(*samples))),True)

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


def decisions(s,t,h):
    for g,u,a,b in shifts(s):
        v=np.vstack([a,b])
        y,x=np.sort(v,axis=1)[:,-2:].T
        ok=(x>y)&(x>=t)&(x+.5*(x-y)>=h)
        ok[:44]&=a.argmax(1)==np.arange(44)//2
        yield ok


def run():
    prior={(int(r['panel']),int(r['shift'])):r for r in csv.DictReader((BASE/'rotation.csv').open())}
    cuts={r['category']:[float(r[k]) for k in ['t','g']] for r in csv.DictReader((BASE/'roles.csv').open())
          if r['t'] and r['mode']=='role' and r['h']=='0.5'}
    data=np.load(ROOT/'signed.npz')
    bank=list(datasets())
    rows=[]
    summary=[]
    paired=[]
    control={}
    for mode in ['full','short','color','mid','midcolor']:
        panels=[(i,c,channels(refs,d,z,data['arr_'+str(i)],mode)) for i,c,refs,d,z in bank]
        if mode=='color':
            color=[x[:,:,6:] for _,_,x in panels]
        if mode=='midcolor':
            assert all(np.array_equal(color[i],x[:,:,6:]) for i,c,x in panels)
        group=[]
        for i,c,s,t,h in fit_scores(panels):
            rr,_,_=simulate(s,i,c,t,h)
            if mode=='full':
                assert np.allclose([t,h],cuts[c],atol=1e-6,rtol=0)
                for r in rr:
                    assert all(r[k]==int(prior[i,r['shift']][k]) for k in list(r)[3:])
            group.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
            a=np.stack(list(decisions(s,t,h)))
            assert np.array_equal(a[:,:44].sum(1),[r['correct'] for r in rr])
            assert np.array_equal(a[:,44:].sum(1),[r['unknown'] for r in rr])
            if mode in ('short','mid'):
                control[i]=a
            if mode in ('color','midcolor'):
                add=a&~control[i]
                lost=control[i]&~a
                paired.append(dict(mode=mode,panel=i,category=c,rescued=add[:,:44].sum(),
                                   lost=lost[:,:44].sum(),new_false=add[:,44:].sum(),
                                   prevented=lost[:,44:].sum()))
        rows.extend(group)
        summary.extend(report(group))
    for tag,out in [('summary',summary),('shifts',rows),('changes',paired)]:
        save(ROOT/('hue-'+tag+'.csv'),out)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
