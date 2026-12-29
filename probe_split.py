"""From CameraLab after probe_tail."""
from probe_offset import samples,regression,gs,np,table,ROOT,save,threadpool_limits
from scipy.special import expit
from scipy.optimize import minimize


def design(source,target):
    def select(panels):
        return [(block,x,y[.5]) for block,x,y in panels]
    maps,mu,center=regression(select(source),select(target),.1,True)
    panels=source+target
    x=np.vstack([v[1] for v in panels])
    pos,neg,mid=[np.vstack([v[2][r] for v in panels]) for r in [0,1,.5]]
    assert np.allclose((pos+neg)/2,mid)
    n=sum(len(v[1]) for v in source)
    weight=np.r_[np.full(n,126/n),np.full(len(x)-n,126/(len(x)-n))]
    assert np.isclose(weight.sum(),252) and np.allclose(np.average(x,axis=0,weights=weight),mu)
    scale=np.ones(len(mu))
    scale[0]=np.sqrt(np.average((x[:,0]-mu[0])**2,weights=weight))
    return maps['both'],mu,scale,(x-mu)/scale,pos,neg,weight


def logistic(x,pos,neg,w):
    def loss(a):
        offset=x@a[:-1]+a[-1]
        l,r=offset-pos,neg-offset
        cost=.5*w@(np.logaddexp(0,l)+np.logaddexp(0,r))
        g=.5*w*(expit(l)-expit(r))
        return cost+.05*a[:-1]@a[:-1],np.r_[x.T@g+.1*a[:-1],g.sum()]
    start=np.zeros(x.shape[1]+1)
    start[-1]=np.average((pos+neg)/2,weights=w)
    rng=np.random.default_rng(2026)
    for _ in range(5):
        v=rng.normal(size=len(start))
        v/=np.linalg.norm(v)
        fd=(loss(start+1e-5*v)[0]-loss(start-1e-5*v)[0])/2e-5
        assert abs(fd-loss(start)[1]@v)<1e-6
    opt=minimize(loss,start,jac=True,method='L-BFGS-B',
                 options=dict(ftol=1e-14,gtol=1e-9,maxiter=1000))
    assert opt.success and abs(opt.jac).max()<1e-4
    return opt.x[:-1],dict(iterations=opt.nit,gradient=abs(opt.jac).max(),intercept=opt.x[-1])


def models(source,target,fold,fit):
    base,mu,scale,x,pos,neg,w=design(source,target)
    alt=base.copy()
    for i in range(2):
        coef,info=logistic(x,pos[:,i],neg[:,i],w)
        alt[:,i]=coef/scale
        fit.append(dict(fold=fold,column=i,**info))
    return mu,dict(mid=base,raw=np.column_stack([alt[:,0],base[:,1]]),
                   confidence=np.column_stack([base[:,0],alt[:,1]]),both=alt)


def evaluate(build,prefix,prior,control,previous):
    gs.rows,gs.audit=[],[]
    fit,logs=[],[]
    for fold,source,target,cal,panels in samples([0,.5,1]):
        mu,configs=build(source,target,fold,fit)
        for arm,w in configs.items():
            def adjust(v,role):
                (s,m,c,right,probe),x,_=v
                shift=(x-mu)@w
                idx=2*probe+np.arange(len(x))%2
                raw=s-shift[idx,0,None]
                conf=c-shift[idx,1]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                assert np.allclose(raw-raw[:,:,:1],s-s[:,:,:1])
                for i in range(2):
                    logs.append(dict(fold=fold,arm=arm,role=role,column=i,n=len(x),
                        lo=shift[:,i].min(),hi=shift[:,i].max(),sd=shift[:,i].std()))
                return raw,m,conf,right,probe
            gs.observe(fold,arm,[adjust(v,'cal') for v in cal],
                       {k:adjust(v,'development') for k,v in panels.items()})
    old=[r for r in table(prior) if r['arm']==previous]
    new=[r for r in gs.rows if r['arm']==control]
    assert len(old)==len(new)==64
    assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items() if k!='arm')
    assert len(gs.rows)==64*len(configs) and len(gs.audit)==4*len(configs)
    for a in gs.audit:
        if a['role']=='hindsight':
            rows=[r for r in gs.rows if r['scope']=='all' and r['fold']==a['fold'] and r['arm']==a['arm']]
            def total(key):
                return sum(r[key] for r in rows)
            assert all(total(k)==a[k] for k in ['known','absent','pairs'])
            if total('unknown')<=a['budget'] and total('false_pairs')<=a['cap']:
                assert total('correct')<=a['correct']
    for suffix,rows in [('',gs.rows),('-audit',gs.audit),('-fit',fit),('-shifts',logs)]:
        save(ROOT/(prefix+suffix+'.csv'),rows)


if __name__=='__main__':
    with threadpool_limits(1):
        evaluate(models,'probe-split','probe-tail','mid','r50p1')
