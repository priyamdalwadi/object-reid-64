"""Panel-level exponential tilting, trained only on retained development categories."""
from gallery_center import scores,split,read,subset,encoder,fit,np,StandardScaler,save,ROOT,threadpool_limits
from look_data import BASE,csv
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax,expit


def panel_fit(x,arm,keep):
    n,m,k=x.shape
    assert n==80*len(keep)==2*m
    idx=np.arange(n)//2
    pos=x[np.arange(n),idx]
    valid=(idx[:,None]//40==np.arange(m)//40)&(idx[:,None]!=np.arange(m))
    neg=x[valid].reshape(n,39,k)
    tilted=arm.startswith('tilt')
    smooth=arm.endswith('smooth')

    def loss(w,detail=False):
        good=pos@w
        logits=neg@w
        if smooth:
            z=logsumexp(logits,axis=1)-np.log(39)
            penalty=np.logaddexp(0,z)
            g=softmax(logits,axis=1)*expit(z)[:,None]
        else:
            penalty=np.logaddexp(0,logits).mean(1)
            g=expit(logits)/39
        group=((np.logaddexp(0,-good)+penalty)/2).reshape(-1,80).mean(1)
        if tilted:
            value=.05*(logsumexp(group/.05)-np.log(len(keep)))
            mass=softmax(group/.05)
        else:
            value=group.mean()
            mass=np.ones(len(keep))/len(keep)
        if detail:
            return mass
        q=np.repeat(mass/160,80)
        grad=neg.reshape(-1,k).T@(g*q[:,None]).ravel()-pos.T@(q*expit(-good))
        grad[:-1]+=w[:-1]/n
        return value+.5*w[:-1]@w[:-1]/n,grad

    center=np.linspace(-.1,.1,k)
    fd=np.array([(loss(center+d)[0]-loss(center-d)[0])/2e-6 for d in np.eye(k)*1e-6])
    diff=np.max(abs(fd-loss(center)[1]))
    res=minimize(loss,np.zeros(k),method='L-BFGS-B',jac=True,options=dict(ftol=1e-14,gtol=1e-9))
    grad=max(abs(res.jac))
    assert diff<1e-6 and grad<1e-5 and res.success
    w=res.x
    parity=0.
    if not tilted:
        ref,_=fit(x,arm,None)
        parity=max(abs(ref-w))
        assert parity<1e-4 and abs(loss(ref)[0]-loss(w)[0])<1e-10
        w=ref
    weights=np.zeros(6)
    weights[keep]=loss(w,True)
    assert np.isclose(weights.sum(),1)
    return w,dict(check=diff,gradient=grad,iterations=res.nit,parity=parity,
                  chairs=weights[:3].sum(),**{'p'+str(i):v for i,v in enumerate(weights)})


def experiment(arm,roles,logs):
    order,families,digest=roles
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    data=read('opposite')
    def fetch(ix):
        return subset(data,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    rows=[]
    for omit in [[0,1,2],[3],[4],[5]]:
        keep=np.setdiff1d(np.arange(6),omit)
        assert not set(families[keep,:80].ravel())&set(families[omit,80:].ravel())
        train=fetch(order[keep,:40])
        inputs=encoder(train)
        x=inputs(train)
        scale=StandardScaler().fit(x.reshape(-1,x.shape[-1]))
        def design(v):
            return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,log=panel_fit(design(x),arm,keep)
        logs.append(dict(arm=arm,omitted=omit[0],**log))
        cal=[design(inputs(fetch(order[i,40:80])))@w for i in keep]
        test={i:design(inputs(fetch(order[i,80:])))@w for i in omit}
        group=[scores(v,0) for v in cal]
        p=np.concatenate([s[m] for s,m,*_ in group])
        h=np.nextafter(max(c[:,44:].max() for _,_,c,_,_ in group),np.inf)
        t=np.nextafter(np.sort(p)[-1-len(p)//500],np.inf)
        assert (p>=t).sum()<=len(p)//500 and np.isfinite(h)
        for i,z in test.items():
            s,m,c,right,probe=scores(z,0)
            accept=(s.max(2)>=t)&(c>=h)
            for scope,n in [('first',1),('all',42)]:
                hits=accept[:n,:44]&right[:n]
                err=accept[:n,44:]
                fp=(s[:n][m[:n]]>=t).sum()
                rows.append(dict(panel=i,arm=arm,ties=(~np.isfinite(c[:n])).sum(),scope=scope,t=t,h=h,correct=hits.sum(),
                     known=44*n,plus=hits[:,::2].sum(),minus=hits[:,1::2].sum(),
                     rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),
                     unknown=err.sum(),absent=40*n,ever=len(set(probe[:n,44:][err])),
                     standalone=fp,pairs=m[:n].sum()))
    assert len(rows)==12
    return rows


if __name__=='__main__':
    with threadpool_limits(1):
        roles=split()
        logs=[]
        rows=experiment('within',roles,logs)
        ref=[r for r in csv.DictReader((BASE/'gallery-center.csv').open()) if r['k']=='0']
        assert len(ref)==12
        for a,b in zip(rows,ref):
            assert all(str(a[key])==b[key] for key in a.keys()&b.keys())
        for arm in ['smooth','tilt_within','tilt_smooth']:
            rows.extend(experiment(arm,roles,logs))
        save(ROOT/'panel-tilt.csv',rows)
        save(ROOT/'panel-tilt-fit.csv',logs)
