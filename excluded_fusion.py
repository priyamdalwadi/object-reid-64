"""Development only. Run after excluded_odds from CameraLab."""
from excluded_cache import read,CATS,ANGLES,np,ROOT,threadpool_limits
from gate_rectangles import save
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def fields(v):
    s,_,c,_,_=v
    r=np.sort(s,axis=2)
    top,second,other=r[:,:,-1],r[:,:,-2],r[:,:,:-1]
    avg,sd=other.mean(2),other.std(2)
    odds=top-logsumexp(other,axis=2)+np.log(21)
    return np.stack([top,c,top-second,odds,second,avg,sd,(top-avg)/np.maximum(sd,1e-6)],2)


def training(x,y,ids,width):
    z=x[:,:width]
    def fit(mask):
        a,b,i=z[mask],y[mask],ids[mask]
        counts=np.bincount(2*i+b,minlength=480).reshape(240,2)
        weights=1/(counts[i,b]*(counts>0).sum(1)[i])
        assert np.allclose(np.bincount(i,weights)[np.unique(i)],1)
        scaler=StandardScaler().fit(a,sample_weight=weights)
        lr=LogisticRegression(C=1.,max_iter=500,tol=1e-9)
        lr.fit(scaler.transform(a),b,sample_weight=weights)
        assert lr.n_iter_[0]<500
        return lambda q:lr.decision_function(scaler.transform(q[:,:width]))
    groups=np.maximum(ids//40-2,0)
    pred=np.full(len(y),np.nan)
    for j in range(4):
        test=groups==j
        pred[test]=fit(~test)(z[test])
    assert np.isfinite(pred).all()
    return pred,fit(np.ones(len(y),bool))


def study(cat,fold,extra=None,outputs=None,learner=None):
    cb,tests=read(cat,fold)
    p=np.concatenate([s[m] for s,m,*_ in cb])
    assert len(p)==1647360
    limit=len(p)//1000
    t=np.nextafter(np.partition(p,-limit-1)[-limit-1],np.inf)
    assert (p>=t).sum()<=limit
    def packed(i,v):
        a=fields(v)
        if extra is not None:
            a=np.dstack([a,extra[i]])
        return a.reshape(-1,a.shape[2])
    x=np.vstack([packed(i,v) for i,v in enumerate(cb)])
    ids=np.concatenate([40*(j%6)+v[-1].ravel() for j,v in enumerate(cb)])
    y=np.concatenate([np.pad(v[3],((0,0),(0,36))).ravel() for v in cb]).astype(int)
    absent=np.tile(np.arange(80)>=44,24*40)
    assert not y[absent].any() and (np.bincount(ids[absent])==144).all()
    mask=absent&(x[:,0]>=t)
    base={}
    widths=(0,2,8) if extra is None else (8,x.shape[1])
    if learner is not None:
        widths=learner.arms
    for width in widths:
        if learner is not None:
            pred,model=learner.train(x,y,ids,width)
        elif width:
            pred,model=training(x,y,ids,width)
        else:
            pred,model=x[:,1],lambda a:a[:,1]
        peak=np.full(240,-np.inf)
        np.maximum.at(peak,ids[mask],pred[mask])
        h=np.sort(peak)[-3]
        assert (peak>h).sum()<=2
        for role,z in [('cross',pred),('refit',model(x))]:
            ok=(x[:,0]>=t)&(z>h)
            q=np.quantile(z[absent],[.5,.99,.999])
            audit.append(dict(category=cat,fold=fold,width=width,role=role,t=t,h=h,
                 correct=(ok&y.astype(bool)).sum(),unknown=(ok&absent).sum(),
                 distinct=len(np.unique(ids[ok&absent])),median=q[0],p99=q[1],p999=q[2],
                 positive_median=np.median(z[y==1]),raw=(p>=t).sum()))
        for a,v in zip(ANGLES,tests):
            s,m,c,right,_=v
            z=model(packed(24+ANGLES.index(a),v)).reshape(c.shape)
            if outputs is not None:
                outputs[cat,fold,width].append((s,m,z,right,v[-1]))
            if not width:
                assert np.array_equal(z,c)
            ok=(s.max(2)>=t)&(z>h)
            hit=ok[:,:44]&right
            err=ok[:,44:]
            if width==widths[0]:
                base[a]=hit,err
            old,bad=base[a]
            for scope,n in [('first',1),('all',len(s))]:
                rows.append(dict(category=cat,fold=fold,width=width,start=a,scope=scope,
                    known=hit[:n].size,correct=hit[:n].sum(),absent=err[:n].size,unknown=err[:n].sum(),
                    wrong=(ok[:n,:44]&~right[:n]).sum(),pairs=m[:n].sum(),
                    false_pairs=((s[:n]>=t)&m[:n]).sum(),eligible=(right[:n]&(s.max(2)[:n,:44]>=t)).sum(),
                    gained=(hit&~old)[:n].sum(),lost=(~hit&old)[:n].sum(),
                    added=(err&~bad)[:n].sum(),prevented=(~err&bad)[:n].sum()))


if __name__=='__main__':
    rows,audit=[],[]
    with threadpool_limits(1):
        for cat in CATS:
            for fold in range(2):
                study(cat,fold)
                print(cat,fold,flush=True)
    assert len(rows)==192 and len(audit)==48
    save(ROOT/'excluded-fusion.csv',rows)
    save(ROOT/'excluded-fusion-audit.csv',audit)
