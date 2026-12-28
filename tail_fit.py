from functools import lru_cache
from scipy.special import expit,logsumexp
from scipy.optimize import minimize,check_grad
from sklearn.preprocessing import StandardScaler
from roles import (np,inputs,truth,save,ROOT,threadpool_limits,NEW,gates,result,folds)


def prepare(data,cats):
    groups=[[],[],[]]
    for c in cats:
        for x in data[c]:
            y=truth(x)
            mass=1/len(cats)/len(data[c])
            for idx,z in enumerate([x[y][:,None,:],x[:44][~y[:44]].reshape(44,21,6),x[44:]]):
                groups[idx].append((z,np.full(len(z),mass/len(z))))
    groups=[tuple(map(np.concatenate,zip(*r))) for r in groups]
    weighted=[(z.reshape(-1,6),np.repeat(w*mass/z.shape[1],z.shape[1]))
              for (z,w),mass in zip(groups,[.5,.25,.25])]
    X,W=map(np.concatenate,zip(*weighted))
    assert np.isclose(sum(W),1)
    scale=StandardScaler().fit(X,sample_weight=W)
    return [(scale.transform(z.reshape(-1,6)).reshape(z.shape),w) for z,w in groups],scale


def objective(theta,groups,mode):
    beta=theta[:-1]
    val=(beta@beta)/48
    grad=theta.copy()/24
    grad[-1]=0
    for i,(x,w) in enumerate(groups):
        sign=-1 if i==0 else 1
        mass=.5 if i==0 else .25
        s=x@beta+theta[-1]
        if mode=='all' or i==0:
            z=s.ravel()
            wt=np.repeat(w/s.shape[1],s.shape[1])
            xi=x.reshape(-1,6)
        else:
            z=.1*logsumexp(s/.1,axis=1)
            wt=w
            xi=np.einsum('ij,ijk->ik',np.exp((s-z[:,None])/.1),x)
        loss=np.logaddexp(0,sign*z)
        value=wt@loss
        if mode in ('tilt','strong'):
            temp=1 if mode=='tilt' else .25
            logw=np.log(wt)+loss/temp
            lse=logsumexp(logw)
            value=.5*(value+temp*lse)
            wt=.5*(wt+np.exp(logw-lse))
        deriv=mass*sign*wt*expit(sign*z)
        val+=mass*value
        grad[:-1]+=deriv@xi
        grad[-1]+=deriv.sum()
    return val,grad


def evaluate(data,mode,log):
    @lru_cache(None)
    def fit(cats):
        groups,scale=prepare(data,cats)
        def f(v):
            return objective(v,groups,mode)
        if not any(r['mode']==mode for r in log):
            err=check_grad(lambda v:f(v)[0],lambda v:f(v)[1],np.linspace(-.4,.4,7),epsilon=1e-7)
            print(mode,'gradient error',err,flush=True)
            assert err<1e-4
        res=minimize(f,np.zeros(7),jac=True,method='L-BFGS-B',
                     options=dict(maxiter=300,ftol=1e-12,gtol=1e-8))
        assert res.success and np.isfinite(res.fun)
        log.append(dict(mode=mode,categories=' '.join(cats),steps=res.nit,
                        gradient=np.max(abs(res.jac)),absent=len(groups[2][0])))
        beta=res.x[:-1]/scale.scale_
        return beta,res.x[-1]-scale.mean_@beta

    def score(cats,c):
        assert c not in cats
        w,b=fit(cats)
        scores=[x@w+b for x in data[c]]
        return [(z[:44],z[44:]) for z in scores]
    for c in data:
        others=tuple(sorted(set(data)-{c}))
        inner=sum([score(tuple(k for k in others if k!=v),v) for v in others],[])
        yield c,inner,score(others,c)


def run():
    data=inputs('role')
    rows=[]
    log=[]
    for mode in ['control','all','maximum','tilt','strong']:
        splits=list(folds(data) if mode=='control' else evaluate(data,mode,log))
        for h in [0,.5]:
            pools={'first_six':[],'last_four':[],'pooled':[]}
            for c,inner,ev in splits:
                t,g=gates(inner,h)
                r=result(ev,h,t,g)
                rows.append(dict(mode=mode,h=h,category=c,t=t,g=g,**r))
                pools['last_four' if c in NEW else 'first_six'].append(r)
                pools['pooled'].append(r)
            for label,parts in pools.items():
                agg={k:sum(a[k] for a in parts) for k in r}
                rows.append(dict(mode=mode,h=h,category=label,t='',g='',**agg))
                if label=='pooled':
                    print(mode,h,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'],flush=True)
    save(ROOT/'tail.csv',rows)
    save(ROOT/'tail-log.csv',log)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
