"""Run in CameraLab after survivor."""
from survivor import (head,split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    threadpool_limits,rotate,ANGLES,csv,LogisticRegression,defaultdict)
from scipy.optimize import minimize
from scipy.special import expit


def pool(z,group,tau):
    size=np.bincount(group)
    assert size.min()>0
    peak=np.full(len(size),-np.inf)
    np.maximum.at(peak,group,z)
    rel=np.exp((z-peak[group])/tau)
    total=np.bincount(group,weights=rel)
    return peak+tau*np.log(total/size),rel/total[group],size


def learn(x,y,source,dst,angle,both,tau,logs,arm):
    a=np.column_stack([x,np.ones(len(x))])*(1-2*y.astype(float))[:,None]
    idx=np.ones(len(y),bool) if both else ~y
    group=source[idx]+240*y[idx]
    assert len(np.unique(group))==240*(1+int(both))
    def loss(w):
        z=a@w
        value=.5*w[:-1]@w[:-1]+np.logaddexp(0,z[~idx]).sum()/320
        r,prob,n=pool(z[idx],group,tau)
        value+=n@np.logaddexp(0,r)/320
        jac=expit(z)/320
        jac[idx]=prob*(n*expit(r))[group]/320
        g=a.T@jac
        g[:-1]+=w[:-1]
        return value,g
    w=np.linspace(-.03,.03,a.shape[1])
    diff=np.array([(loss(w+d)[0]-loss(w-d)[0])/2e-6 for d in np.eye(len(w))*1e-6])
    check=max(abs(diff-loss(w)[1]))
    sol=minimize(loss,np.zeros_like(w),jac=True,method='L-BFGS-B',
                 options=dict(ftol=1e-14,gtol=1e-9,maxiter=1000))
    grad=max(abs(sol.jac))
    assert sol.success and check<1e-5 and grad<1e-4,(sol.message,check,grad)
    _,prob,n=pool(a[idx]@sol.x,group,tau)
    assert np.allclose(np.bincount(group,weights=prob),1)
    ess=1/np.bincount(group,weights=prob**2)
    for c in range(1+int(both)):
        sel=slice(240*c,240*(c+1))
        def peak(v,width):
            return np.bincount(group*width+v[idx],weights=prob,
                               minlength=len(n)*width).reshape(len(n),width)[sel].max(1)
        logs.append(dict(arm=arm,width=x.shape[1],positive=c,sources=240,rows=n[sel].sum(),
                    ess_min=ess[sel].min(),ess_median=np.median(ess[sel]),ess_mean=ess[sel].mean(),
                    winner_peak_mean=peak(dst,40).mean(),start_peak_mean=peak(angle,4).mean(),
                    check=check,gradient=grad))
    return sol.x


def main():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    ob=read('pose-fold')
    refs=[ref for i,cat,ref,d,_ in datasets() if i>=6]
    assert len(refs)==4 and all(len(v['low'])==48 for v in refs)
    with (ROOT/'fixed-coverage.csv').open() as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==8 and all(r['single']==r['n'] for r in audit)
    X,Y,meta=[],[],[]
    starts=[]
    for omit in [[0,1,2],[3],[4],[5]]:
        keep=np.setdiff1d(np.arange(6),omit)
        assert not set(fam[keep,:40].ravel())&set(fam[omit,:40].ravel())
        run=head(fetch(order[keep,:40]),refs)
        for i in omit:
            for angle in ANGLES:
                d=subset(ob,slice(160*i,160*i+160)) if angle%90 else fetch(order[i,:40])
                v,_,_,right,probe,win=run(rotate(d,angle))
                assert (np.bincount(probe.ravel())==80).all()
                starts.extend([angle//45]*probe.size)
                X.append(v.reshape(-1,17))
                meta.append(np.column_stack([np.full(probe.size,i),probe.ravel(),win.ravel(),
                             (np.indices(probe.shape)[1]<44).ravel()]))
                Y.append(np.pad(right,((0,0),(0,36))).ravel())
    x,y=np.vstack(X),np.concatenate(Y)
    assert len(x)==len(y)==76800
    print('training',y.sum(),len(y),'constant',np.flatnonzero(np.ptp(x,axis=0)==0),flush=True)
    panel,src,dst,known=np.vstack(meta).T
    assert y.sum()==42186 and ((known==1)&~y).sum()==54
    scale=StandardScaler().fit(x)
    models={}
    logs=[]
    z=np.linspace(-10,10,11)
    for temp in [1,.25]:
        r,prob,n=pool(z,np.arange(len(z)),temp)
        assert np.array_equal(r,z) and np.array_equal(n*prob*expit(r),expit(z))
    for width in [2,17]:
        features=scale.transform(x)[:,:width]
        clf=LogisticRegression(C=1,max_iter=2000,tol=1e-10)
        clf.fit(features,y,sample_weight=np.ones(len(y))/320)
        assert clf.n_iter_[0]<2000
        models['base',width]=clf
        for both in [False,True]:
            for tau in [1,.25]:
                arm=('both' if both else 'negative')+str(tau)
                models[arm,width]=learn(features,y,panel*40+src,dst,np.array(starts),both,tau,logs,arm)
    def confidence(v,k):
        design=scale.transform(v.reshape(-1,17))[:,:k[1]]
        if k[0]=='base':
            c=models[k].decision_function(design)
        else:
            c=design@models[k][:-1]+models[k][-1]
        return np.where(v[:,:,1]>0,c.reshape(v.shape[:2]),-np.inf)
    archive=[r for r in table('survivor') if r['pct']=='100']
    run=head(fetch(order[:,:40]),refs)
    cal=[run(fetch(ix[40:80])) for ix in order]
    p=np.concatenate([s[m] for _,s,m,*_ in cal])
    assert len(p)==411840 and len(p)*35//10000==1441
    t=np.nextafter(np.sort(p)[-1442],np.inf)
    assert (p>=t).sum()<=1441
    hs={k:np.nextafter(max(confidence(v,k)[:,44:].max() for v,*_ in cal),np.inf) for k in models}
    assert np.isfinite(list(hs.values())).all()
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    rows=[]
    budget=defaultdict(list)
    for (group,cat,angle),d in test.items():
        v,s,m,right,probe,_=run(d)
        raw=v[:,:,0]>=t
        ceiling=raw[:,:44]&right
        for k,h in hs.items():
            c=confidence(v,k)
            c=np.where(raw,c,-np.inf)
            budget[group,k].append((c[:,:44][right],c[:,44:].ravel(),right.size))
            accept=raw&(c>=h)
            hit=accept[:,:44]&right
            if k[0]=='base':
                prev=hit
            for scope,n in [('first',1),('all',len(v))]:
                err=accept[:n,44:]
                a=hit[:n]
                counts=dict(correct=a.sum(),known=a.size,plus=a[:,::2].sum(),minus=a[:,1::2].sum(),
                    rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),
                    unknown=err.sum(),absent=err.size,ever=len(set(probe[:n,44:][err])),
                    false_pairs=(s[:n][m[:n]]>=t).sum(),pairs=m[:n].sum())
                prior,=[r for r in archive if int(r['width'])==k[1] and r['category']==cat and r['start']==str(angle) and r['scope']==scope]
                assert t==float(prior["t"]) and ceiling[:n].sum()==int(prior["eligible"])
                for key,val in counts.items():
                    if k[0]=='base' or key in ['rank','false_pairs','pairs']:
                        assert str(val)==prior[key]
                rows.append(dict(group=group,category=cat,start=angle,scope=scope,arm=k[0],width=k[1],t=t,h=h,
                    eligible=ceiling[:n].sum(),gained=(a&~prev[:n]).sum(),lost=(~a&prev[:n]).sum(),**counts))
    assert len(rows)==440
    diagnostic=[]
    for (group,k),items in budget.items():
        good,bad,size=zip(*items)
        a,b=np.concatenate(good),np.concatenate(bad)
        threshold=np.sort(b)[-1-(len(b)-1)//100]
        assert (b>threshold).sum()*100<len(b)
        diagnostic.append(dict(group=group,arm=k[0],width=k[1],correct=(a>threshold).sum(),
                               known=sum(size),unknown=(b>threshold).sum(),absent=len(b)))
    save(ROOT/'source-tilt.csv',rows)
    save(ROOT/'source-tilt-mining.csv',logs)
    save(ROOT/'source-tilt-budget.csv',diagnostic)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
