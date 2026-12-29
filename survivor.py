"""Run after visibility from CameraLab."""
from sklearn.linear_model import LogisticRegression
from cue_ablation import (split,coverage,table,read,subset,datasets,np,save,ROOT,fit,GROUPS,
                          StandardScaler,scores,threadpool_limits,encoder,rotate,ANGLES)


from kiss_metric import metric,pack,compare,normalize,csv
from record64 import encode
from collections import defaultdict


def head(train,refs,with_blob=False,context=None):
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for key,width in [('low',256),('sig',128)]:
        mu=train[key].mean(0)
        model[key+'_mean']=mu
        p=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
        views=list(np.split(train[key],len(train[key])//160))+[r[key] for r in refs]
        lam,u,_=metric([normalize((v-mu).astype(float)) for v in views])
        model[key+'_proj']=(((u*np.sqrt(lam))@u.T)@p).astype('f')
    def enc(d):
        return compare(model,pack(model,d,2),subset(d,slice(1,None,2)))[1]
    x=enc(train)
    scale=StandardScaler().fit(x.reshape(-1,15))
    def design(v):
        return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
    w,_=fit(design(x),'smooth',None)
    def run(d):
        raw=enc(d)
        a=design(raw)
        z=a@w
        n=z.shape[1]
        s,mask,c,right,probe=scores(z,0)
        ids=(np.arange(n)[:,None]+np.arange(22))%n
        q=2*probe+np.arange(2*n)%2
        order=np.argsort(s,axis=2,kind='stable')
        top,second=order[:,:,-1],order[:,:,-2]
        r=np.arange(n)[:,None]
        win=ids[r,top]
        runner=ids[r,second]
        best=z[q,win]
        gap=best-z[q,runner]
        assert np.array_equal(c,np.where(gap>0,best+.5*gap,-np.inf))
        assert np.array_equal(right,(gap[:,:44]>0)&(win[:,:44]==probe[:,:44]))
        blob=pack(model,d,2)
        assert len(blob)==64*n
        features=np.dstack([best,gap,raw[q,win]])
        assert np.isfinite(features).all()
        result=features,s,mask,right,probe,win
        if context is not None:
            return result+(context(model,design,w,blob),)
        return result+(blob,) if with_blob else result
    return run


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
    for omit in [[0,1,2],[3],[4],[5]]:
        keep=np.setdiff1d(np.arange(6),omit)
        assert not set(fam[keep,:40].ravel())&set(fam[omit,:40].ravel())
        run=head(fetch(order[keep,:40]),refs)
        for i in omit:
            for angle in ANGLES:
                d=subset(ob,slice(160*i,160*i+160)) if angle%90 else fetch(order[i,:40])
                v,_,_,right,probe,win=run(rotate(d,angle))
                assert (np.bincount(probe.ravel())==80).all()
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
    for pct in [100,10,2]:
        mass=y.astype(float)
        for i in range(6):
            neg=(panel==i)&~y
            need=(neg.sum()*pct+99)//100
            threshold=np.sort(x[neg,0])[-need]
            use=neg&(x[:,0]>=threshold)
            mass[use]=neg.sum()/use.sum()
            assert np.isclose(mass[neg].sum(),neg.sum())
            logs.append(dict(pct=pct,panel=i,total=neg.sum(),kept=use.sum(),extra=use.sum()-need,
                wrong_known=known[use].sum(),sources=len(set(src[use])),winners=len(set(dst[use])),
                peak=np.bincount(src[use]).max()))
        assert np.isclose(mass.sum()/320,240)
        for width in [2,17]:
            clf=LogisticRegression(C=1,max_iter=2000,tol=1e-10)
            clf.fit(scale.transform(x)[:,:width],y,sample_weight=mass/320)
            assert clf.n_iter_[0]<2000
            models[pct,width]=clf
    def confidence(v,k):
        c=models[k].decision_function(scale.transform(v.reshape(-1,17))[:,:k[1]]).reshape(v.shape[:2])
        return np.where(v[:,:,1]>0,c,-np.inf)
    archive=[r for r in table('visibility') if r['arm']=='full2' and r['limit']=='1441']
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
            if k==(100,2):
                prev=hit
            for scope,n in [('first',1),('all',len(v))]:
                err=accept[:n,44:]
                a=hit[:n]
                counts=dict(correct=a.sum(),known=a.size,plus=a[:,::2].sum(),minus=a[:,1::2].sum(),
                    rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),
                    unknown=err.sum(),absent=err.size,ever=len(set(probe[:n,44:][err])),
                    false_pairs=(s[:n][m[:n]]>=t).sum(),pairs=m[:n].sum())
                prior,=[r for r in archive if r['category']==cat and r['start']==str(angle) and r['scope']==scope]
                assert t==float(prior["t"]) and ceiling[:n].sum()==int(prior["eligible"])
                for key,val in counts.items():
                    if k==(100,2) or key in ['rank','false_pairs','pairs']:
                        assert str(val)==prior[key]
                rows.append(dict(group=group,category=cat,start=angle,scope=scope,pct=k[0],width=k[1],t=t,h=h,
                    eligible=ceiling[:n].sum(),gained=(a&~prev[:n]).sum(),lost=(~a&prev[:n]).sum(),**counts))
    assert len(rows)==264
    diagnostic=[]
    for (group,k),items in budget.items():
        good,bad,size=zip(*items)
        a,b=np.concatenate(good),np.concatenate(bad)
        threshold=np.sort(b)[-1-(len(b)-1)//100]
        assert (b>threshold).sum()*100<len(b)
        diagnostic.append(dict(group=group,pct=k[0],width=k[1],correct=(a>threshold).sum(),
                               known=sum(size),unknown=(b>threshold).sum(),absent=len(b)))
    save(ROOT/'survivor.csv',rows)
    save(ROOT/'survivor-mining.csv',logs)
    save(ROOT/'survivor-budget.csv',diagnostic)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
