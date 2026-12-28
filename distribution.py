from functools import lru_cache
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from cohort import (np, galleries, read, subset, center, compare, NEW, result,
                    ROOT, threadpool_limits, gates, save)


def layout(mode):
    return np.r_[0:20,32:44] if mode in ('pad','both') else np.arange(48)


def encode(blob,profile,mode):
    g=np.frombuffer(blob,'u1').reshape(22,64)
    parts=[g[:,layout(mode)]]
    if mode!='quantile':
        parts.append(g[:,48:])
    if mode in ('both','quantile'):
        z=profile[:88:2].reshape(22,2,16).astype(float)
        parts.append(np.rint(z.sum(1)/np.maximum(1,(z[:,:,:1]>0).sum(1))).astype('u1'))
    if mode=='pad':
        parts.append(np.zeros((22,16),'u1'))
    rec=np.hstack(parts)
    assert rec.nbytes==1408
    return rec.tobytes()


def features(m,blob,q,probe,mode):
    g=np.frombuffer(blob,'u1').reshape(-1,64)
    j=layout(mode)
    expanded=np.zeros_like(g)
    expanded[:,j]=g[:,:len(j)]
    if len(j)==32:
        m['low_proj'][:,160:]=0
        m['sig_proj'][:,96:]=0
    if mode!='quantile':
        expanded[:,48:]=g[:,len(j):len(j)+16]
    _,x=compare(m,expanded.tobytes(),q)
    if mode=='quantile':
        x=x[:,:,:2]
    if mode in ('both','quantile'):
        a=g[None,:,48:].astype(float)
        b=probe[:,None].astype(float)
        valid=(a[:,:,0]>0)&(b[:,:,0]>0)
        delta=np.abs(a-b).reshape(len(b),len(g),4,4).mean(2)
        x=np.concatenate([x,np.log1p(delta)*valid[:,:,None],valid[:,:,None]],axis=2)
    return x


def split(data, audit, mode):
    @lru_cache(None)
    def train(cats):
        samples=[]
        for c in cats:
            for x in data[c]:
                y=np.zeros(x.shape[:2],bool)
                y[np.arange(44),np.arange(44)//2]=True
                w=np.full(y.shape,.25/((len(x)-44)*22))
                w[:44]=.25/(44*21)
                w[y]=.5/44
                samples.append((x.reshape(-1,x.shape[2]),y.ravel(),w.ravel()/len(data[c])))
        x,y,w=map(np.concatenate,zip(*samples))
        w/=w.mean()
        assert np.isfinite(x).all()
        keep=np.ptp(x,axis=0)>0
        const=x[0,~keep]
        x=x[:,keep]
        scaler=StandardScaler().fit(x,sample_weight=w)
        assert np.isfinite(scaler.scale_).all() and (scaler.scale_>0).all()
        assert np.isfinite(scaler.transform(x)).all()
        model=LogisticRegression(max_iter=1000).fit(scaler.transform(x),y,sample_weight=w)
        assert np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all()
        return scaler,model,keep,const

    @lru_cache(None)
    def predict(cats,c):
        assert c not in cats
        scaler,model,keep,const=train(cats)
        out=[]
        for x in data[c]:
            assert np.isfinite(x).all()
            z=scaler.transform(x.reshape(-1,x.shape[2])[:,keep])
            assert np.isfinite(z).all()
            s=model.decision_function(z).reshape(x.shape[:2])
            assert np.isfinite(s).all()
            audit.append(dict(mode=mode,fit=' '.join(cats),category=c,panel=len(out),
                              removed=' '.join(map(str,np.flatnonzero(~keep))),
                              changed=int(np.any(x[:,:,~keep]!=const))))
            out.append((s[:44],s[44:]))
        return out
    for c in data:
        others=tuple(sorted(set(data)-{c}))
        inner=sum([predict(tuple(v for v in others if v!=k),k) for k in others],[])
        yield c,inner,predict(others,c)


def run():
    profiles=read('distribution')
    rows=[]
    audit=[]
    for mode in ['lab','pad','both','quantile']:
        data={}
        for i,(cat,refs,blob,q) in enumerate(galleries()):
            profile=profiles['arr_'+str(i)]
            probe=np.vstack([profile[1:88:2],profile[88:]])
            packed=encode(blob,profile,mode)
            m=center(subset(refs,slice(0,None,4)),.5)
            x=features(m,packed,q,probe,mode)
            if mode=='lab':
                assert packed==blob
            data.setdefault(cat,[]).append(x)
        folds=list(split(data,audit,mode))
        for h in [0,.5]:
            sets={'first_six':[],'last_four':[],'pooled':[]}
            for c,inner,ev in folds:
                t,g=gates(inner,h)
                r=result(ev,h,t,g)
                rows.append(dict(mode=mode,h=h,category=c,t=t,g=g,**r))
                sets['last_four' if c in NEW else 'first_six'].append(r)
                sets['pooled'].append(r)
            for label,parts in sets.items():
                agg={k:sum(a[k] for a in parts) for k in r}
                rows.append(dict(mode=mode,h=h,category=label,t='',g='',**agg))
                if label!='first_six':
                    print(mode,h,label,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'],flush=True)
    save(ROOT/'distribution.csv',rows)
    save(ROOT/'distribution-audit.csv',audit)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
