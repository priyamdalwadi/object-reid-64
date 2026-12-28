"""Smooth tail risk on cross-fitted physical pair features."""
from scipy.optimize import minimize
from scipy.special import expit
from invariant import (main,np,BASE,ROOT,csv,save,masked,gallery,gates,
                       trials,audit,threadpool_limits)
from patch_product import ties
from angle_fit import balanced

ARMS=dict(precise={},neg5={False:.05},neg1={False:.01},both={False:.01,True:.15})


def samples(groups,scale):
    rows=[]
    for j,data in enumerate(groups):
        x,y,w=balanced(data,None)
        valid=data[1]
        ids=np.arange(len(valid))//2
        eligible=valid[np.arange(len(ids)),ids]
        a,b=np.nonzero(valid&eligible[:,None])
        assert np.array_equal(x,data[0][a,b]) and np.array_equal(y,ids[a]==b)
        rows.append((x,y,w,32*j+ids[a],32*j+b))
    x,y,w,q,e=map(np.concatenate,zip(*rows))
    z=np.column_stack([scale.transform(x),np.ones(len(x))])
    return {k:(z[y==k]*(1-2*int(k)),w[y==k]/w[y==k].sum(),q[y==k],e[y==k])
            for k in (False,True)}


def loss(v,groups,arms,report=None,by_id=False):
    n=groups[False][0].shape[1]
    b=v[:n]
    grad=np.zeros_like(v)
    grad[:n-1]=b[:-1]/24
    value=b[:-1]@b[:-1]/48
    for k,(x,w,q,e) in groups.items():
        logits=x@b
        losses=np.logaddexp(0,logits)
        avg=w@losses
        weights=w
        if k in arms:
            index=n+list(arms).index(k)
            eta=v[index]
            if k and by_id:
                mass=np.bincount(q,weights=w)
                losses=np.bincount(q,weights=w*losses)[q]/mass[q]
            a=(losses-eta)/.02
            tail=w*expit(a)/arms[k]
            avg=.5*(avg+eta+.02*(w@np.logaddexp(0,a))/arms[k])
            weights=.5*(w+tail)
            grad[index]=.25*(1-tail.sum())
            if report is not None:
                t=tail/tail.sum()
                mass=np.bincount(q,weights=t)
                subset=losses>=eta
                key='pos' if k else 'neg'
                report[key+'_rows']=subset.sum()
                report[key+'_probes']=len(np.unique(q[subset]))
                report[key+'_templates']=len(np.unique(e[subset]))
                report[key+'_effective']=1/(mass@mass)
                report[key+'_largest']=mass.max()
        grad[:n]+=.5*((weights*expit(logits))@x)
        value+=.5*avg
    return value,grad


def optimize(groups,base,arms,log,by_id=False):
    coef,bias,scale=base
    start=np.r_[coef*scale.scale_,bias+coef@scale.mean_]
    v=np.r_[start,[np.quantile(np.logaddexp(0,groups[k][0]@start),1-a) for k,a in arms.items()]]
    def fun(u):
        return loss(u,groups,arms,by_id=by_id)
    eps=np.eye(len(v))*1e-6
    finite=np.array([(fun(v+d)[0]-fun(v-d)[0])/2e-6 for d in eps])
    check=np.max(abs(finite-fun(v)[1]))
    assert check<1e-6,check
    result=minimize(fun,v,jac=True,method='L-BFGS-B',options=dict(gtol=1e-9,ftol=1e-13,maxiter=2000))
    norm=np.max(abs(result.jac))
    assert result.success and norm<1e-5,(result.message,norm)
    log.update(status=result.status,iterations=result.nit,gradient=norm,check=check)
    for c in ['pos','neg']:
        for col in ['rows','probes','templates','effective','largest']:
            log[c+'_'+col]=''
    loss(result.x,groups,arms,log,by_id=by_id)
    beta=result.x[:len(coef)]/scale.scale_
    return beta,result.x[len(coef)]-beta@scale.mean_,scale


def run():
    logs=[]
    rows=[]
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'invariant-axes.csv').open())}

    def review(mode,i,fit,ca,ev,base):
        groups=samples(fit,base[2])
        models=dict(original=base)
        for name,arms in ARMS.items():
            log=dict(mode=mode,panel=i,arm=name)
            models[name]=optimize(groups,base,arms,log)
            logs.append(log)
        for name,model in models.items():
            t,h=gates([gallery(masked(model,ca),0)[:2]],.5)
            block=trials(masked(model,ev),140)
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if name=='original':
                    assert all(d[k]==int(prior[mode,scope,str(i)][k]) for k in d)
                d['ties']=ties(block[:n])
                rows.append(dict(mode=mode,arm=name,scope=scope,panel=i,t=t,h=h,**d))
    main(True,head_review=review)
    for mode,arm,scope in dict.fromkeys((r['mode'],r['arm'],r['scope']) for r in rows):
        group=[r for r in rows if (r['mode'],r['arm'],r['scope'])==(mode,arm,scope)]
        assert len(group)==3
        d={key:sum(r[key] for r in group) for key in list(rows[0])[6:]}
        rows.append(dict(mode=mode,arm=arm,scope=scope,panel='pooled',t='',h='',**d))
        print(mode,arm,scope,d['correct'],d['unknown'],d['false_pairs'],d['rank'])
    save(ROOT/'tail-risk.csv',rows)
    save(ROOT/'tail-risk-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
