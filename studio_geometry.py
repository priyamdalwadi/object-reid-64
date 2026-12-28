from nuisance import (np,ROOT,save,threadpool_limits,datasets,profiles,transform,
                      enroll,compare,adjust,subset,simulate,verify)
from hue import truth,gates,logistic,score,lru_cache
from signed import report


def record(blob,v,mode):
    r=np.frombuffer(blob,'u1').reshape(-1,64).copy()
    r[:,58:]=0
    codes=np.rint(255*v.reshape(-1,2,6).mean(1)).astype('u1')
    if mode in ['height','position','combined']:
        r[:,58:60]=codes[:,:2]
    if mode in ['shape','combined']:
        r[:,60:]=codes[:,2:]
    out=r.tobytes()
    assert len(out)==64*len(codes)
    assert np.array_equal(np.frombuffer(out,'u1').reshape(-1,64),r)
    return out


def features(raw,blob,probe,mode,scale,shift):
    r=np.frombuffer(blob,'u1').reshape(-1,64)[:,58:].astype(float)/255
    base=adjust(raw,blob,2,0)
    terms=[base]
    midpoint=probe[:,:2].mean(1,keepdims=True)
    y=midpoint+shift+scale*(probe[:,:2]-midpoint)
    clipped=((y<0)|(y>1)).any(1)
    y=y.clip(0,1)
    if mode in ['height','position','combined']:
        diff=abs((y[:,1]-y[:,0])[:,None]-(r[:,1]-r[:,0])[None])
        terms.append(np.log1p(255*diff))
    if mode in ['position','combined']:
        terms.append(np.log1p(255*abs(y.mean(1)[:,None]-r[:,:2].mean(1)[None])))
    if mode in ['shape','combined']:
        terms.append(np.log1p(255*abs(probe[:,None,2:]-r[None,:,2:]).mean(2)))
    return np.dstack(terms),int(clipped.sum())


def run():
    source=np.load(ROOT/'studio.npz')
    colors=np.load(ROOT/'signed.npz')
    bank=[]
    for i,c,ref,d,z in datasets():
        p=profiles(z,colors['arr_'+str(i)])
        a,_=transform(ref,d,4,.5)
        m,blob,pad=enroll(ref,subset(a,slice(0,None,2)),p[::2])
        raw=compare(m,pad,subset(a,slice(1,None,2)),p[1::2],'control')
        bank.append((i,c,raw,blob,source['arr_'+str(i)]))
    summary=[]
    audit=[]
    rows=[]
    for mode in ['pad','height','position','shape','combined']:
        panels=[]
        for i,c,raw,blob,v in bank:
            rec=record(blob,v[::2,:6],mode)
            x,n=features(raw,rec,v[1::2,:6],mode,1,0)
            assert n==0 and np.array_equal(x[:,:,:8],adjust(raw,blob,2,0))
            panels.append((i,c,x))
        frozen=list(fits(panels))
        for condition,scale,shift in [('clean',1,0),('smaller',.9,0),('larger',1.1,0),
                                      ('up',1,-.05),('down',1,.05)]:
            label=mode+'_'+condition
            group=[]
            for i,c,model,t,h in frozen:
                _,_,raw,blob,v=bank[i]
                rec=record(blob,v[::2,:6],mode)
                x,n=features(raw,rec,v[1::2,:6],mode,scale,shift)
                if mode in ['shape','pad'] or condition=='clean':
                    assert np.array_equal(x,panels[i][2])
                audit.append(dict(mode=label,panel=i,category=c,images=len(v),
                                  fallback=int(v[:,-1].sum()),probes=len(v)//2,clipped=n))
                if mode in ['shape','pad'] and condition!='clean':
                    continue
                s=score(x,model)
                rr,_,_=simulate(s,i,c,t,h)
                group.extend(dict(mode=label,t=t,h=h,**r) for r in rr)
            if group:
                counts=report(group)
                if label=='pad_clean':
                    verify(counts,'project4x0.5','nuisance-summary.csv')
                summary.extend(counts)
                if condition=='clean':
                    rows.extend(group)
    for name,data in [('summary',summary),('shifts',rows),('audit',audit)]:
        save(ROOT/('studio-'+name+'.csv'),data)


# Same category fits as hue.py, returning the head for stress tests.
def fits(panels):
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
                yield i,c,fit(tr),t,h


if __name__=='__main__':
    with threadpool_limits(1):
        run()
