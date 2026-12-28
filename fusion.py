"""Tree fusion on fixed 64-byte records with nested, category-held-out gates."""
from nuisance import (np,ROOT,save,threadpool_limits,datasets,profiles,transform,
                      enroll,compare,adjust,subset,simulate,report,verify)
from profile_metric import decode
from hue import truth,gates,logistic,score,lru_cache
from sklearn.ensemble import HistGradientBoostingClassifier
from time import perf_counter
import pickle


def inputs():
    cache=np.load(ROOT/'signed.npz')
    for i,c,ref,d,z in datasets():
        p=profiles(z,cache['arr_'+str(i)])
        a,_=transform(ref,d,4,.5)
        m,blob,pad=enroll(ref,subset(a,slice(0,None,2)),p[::2])
        raw=compare(m,pad,subset(a,slice(1,None,2)),p[1::2],'control')
        x=adjust(raw,blob,2,0)
        residual=p[1::2].reshape(-1,24).astype(float)[:,None]-decode(blob)[None]
        v=residual.reshape(*x.shape[:2],4,6)
        assert np.allclose(np.log1p(abs(v).mean(2)),x[:,:,2:])
        yield i,c,np.dstack([x,np.log1p(abs(v.mean(2))),np.log1p(v.std(2))])


def train(mode,x,y,w):
    if mode=='linear':
        return logistic((x,y,w),True)
    signs=[1,1]+[-1]*6+[0]*(x.shape[1]-8)
    model=HistGradientBoostingClassifier(
        loss='log_loss',learning_rate=.08,max_iter=80,max_leaf_nodes=7,
        max_depth=3,min_samples_leaf=32,l2_regularization=1,max_bins=255,
        monotonic_cst=None if mode=='free' else signs,early_stopping=False,random_state=2026)
    return model.fit(x,y,sample_weight=w*(2400/w.sum()))


def prediction(x,model):
    if isinstance(model,tuple):
        return score(x,model)
    return model.decision_function(x.reshape(-1,x.shape[2])).reshape(x.shape[:2])


def folds(panels,mode):
    bank={}
    for i,c,x in panels:
        u=np.arange(22,x.shape[1])
        bank.setdefault(c,[]).append(x[np.r_[np.arange(44),2*u+u%2],:22])

    @lru_cache(None)
    def fit(cats):
        samples=[]
        for c in cats:
            for x in bank[c]:
                y=truth(x)
                w=np.full(y.shape,.25/((len(x)-44)*22))
                w[:44]=.25/(44*21)
                w[y]=.5/44
                samples.append((x.reshape(-1,x.shape[2]),y.ravel(),w.ravel()/len(bank[c])))
        return train(mode,*map(np.concatenate,zip(*samples)))

    for c in bank:
        tr=tuple(sorted(set(bank)-{c}))
        inner=[]
        for b in tr:
            head=fit(tuple(k for k in tr if k!=b))
            for x in bank[b]:
                s=prediction(x,head)
                inner.append((s[:44],s[44:]))
        t,h=gates(inner,.5)
        model=fit(tr)
        for i,k,x in panels:
            if k!=c:
                continue
            start=perf_counter()
            s=prediction(x,model)
            elapsed=perf_counter()-start
            assert np.isfinite(s).all()
            audit=dict(mode=mode,panel=i,category=c,bytes=len(pickle.dumps(model,protocol=5)),
                       pairs=s.size,unique=len(np.unique(s)),seconds=elapsed)
            yield i,c,s,t,h,audit
    fit.cache_clear()


def run():
    bank=list(inputs())
    rows=[]
    summary=[]
    logs=[]
    for mode in ['linear','free','monotone','expanded']:
        panels=[(i,c,x if mode=='expanded' else x[:,:,:8].copy()) for i,c,x in bank]
        group=[]
        for i,c,s,t,h,audit in folds(panels,mode):
            rr,_,_=simulate(s,i,c,t,h)
            group.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
            logs.append(audit)
        counts=report(group)
        if mode=='linear':
            verify(counts,'project4x0.5','nuisance-summary.csv')
        summary.extend(counts)
        rows.extend(group)
    for name,data in [('summary',summary),('shifts',rows),('audit',logs)]:
        save(ROOT/('fusion-'+name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
