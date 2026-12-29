"""Check gallery context for assisted-full KISS winners."""
from sklearn.linear_model import LogisticRegression
from cue_ablation import (split,coverage,table,read,subset,datasets,np,save,ROOT,fit,GROUPS,
                          StandardScaler,scores,threadpool_limits,encoder,rotate,ANGLES)


from kiss_metric import metric,pack,compare,normalize,csv
from record64 import encode
from collections import defaultdict


def peers(blob,query,ids,q,win):
    def decode(b):
        return np.frombuffer(b,'u1').reshape(-1,64)
    g=decode(blob)
    n=len(g)
    a=np.vstack([g,decode(query)])
    terms=[]
    for sl in (slice(32),slice(32,48)):
        bits=np.unpackbits(a[:,sl],axis=1).astype(float)*2-1
        terms.append(bits@bits[:n].T/bits.shape[1])
    u=np.stack(terms,axis=2)
    v=a[:,48:].reshape(-1,4,4).astype(float)
    delta=-np.log1p(abs(v[:,None]-v[None,:n]))
    output=[]
    for i,r in enumerate(ids):
        w=win[i]
        j=q[i]+n
        other=np.broadcast_to(r,(len(w),22))
        p=other[other!=w[:,None]].reshape(-1,21)
        assert np.all(p!=w[:,None])
        mask=(v[j,None,:,0]>0)&(v[w,None,:,0]>0)&(v[p,: ,0]>0)
        support=mask.sum(2)
        ok=np.broadcast_to((support>0)[:,:,None],p.shape+(6,)).copy()
        ok[:,:,:2]=True
        count=np.maximum(1,ok.sum(1))
        def side(idx):
            lab=(delta[idx[:,None],p]*mask[...,None]).sum(2)/np.maximum(1,support[...,None])
            return np.dstack([u[idx[:,None],p],lab])
        x,y=side(j),side(w)
        def center(z):
            return (z-((z*ok).sum(1)/count)[:,None])*ok
        b,c=center(x),center(y)
        den=np.sqrt((b*b).sum(1)*(c*c).sum(1))
        corr=np.divide((b*c).sum(1),den,out=np.zeros_like(den),where=den>1e-12)
        output.append(np.hstack([corr,(abs(x-y)*ok).sum(1)/count]))
    return np.stack(output)


def head(train,refs):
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
        a=design(enc(d))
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
        extra=peers(blob,encode(model,subset(d,slice(1,None,2))),ids,q,win)
        features=np.dstack([best,gap,extra])
        assert np.isfinite(features).all()
        return features,s,mask,right,probe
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
    X,Y=[],[]
    for omit in [[0,1,2],[3],[4],[5]]:
        keep=np.setdiff1d(np.arange(6),omit)
        assert not set(fam[keep,:40].ravel())&set(fam[omit,:40].ravel())
        run=head(fetch(order[keep,:40]),refs)
        for i in omit:
            for angle in ANGLES:
                d=subset(ob,slice(160*i,160*i+160)) if angle%90 else fetch(order[i,:40])
                v,_,_,right,probe=run(rotate(d,angle))
                assert (np.bincount(probe.ravel())==80).all()
                X.append(v.reshape(-1,14))
                Y.append(np.pad(right,((0,0),(0,36))).ravel())
    x,y=np.vstack(X),np.concatenate(Y)
    assert len(x)==len(y)==76800
    print('training',y.sum(),len(y),'constant',np.flatnonzero(np.ptp(x,axis=0)==0),flush=True)
    scale=StandardScaler().fit(x)
    models={}
    for k in [2,14]:
        clf=LogisticRegression(C=1,max_iter=2000,tol=1e-10)
        clf.fit(scale.transform(x)[:,:k],y,sample_weight=np.full(len(y),1/320))
        assert clf.n_iter_[0]<2000
        models[k]=clf
    def confidence(v,k):
        if k:
            c=models[k].decision_function(scale.transform(v.reshape(-1,14))[:,:k]).reshape(v.shape[:2])
        else:
            c=v[:,:,0]+.5*v[:,:,1]
        return np.where(v[:,:,1]>0,c,-np.inf)
    archive=[r for r in table('kiss-metric') if r['arm']=='assisted_full']
    run=head(fetch(order[:,:40]),refs)
    (t,h0),={(float(r['t']),float(r['h'])) for r in archive}
    cal=[run(fetch(ix[40:80])) for ix in order]
    p=np.concatenate([s[m] for _,s,m,*_ in cal])
    assert t==np.nextafter(np.sort(p)[-824],np.inf)
    hs={k:np.nextafter(max(confidence(v,k)[:,44:].max() for v,*_ in cal),np.inf) for k in [0,2,14]}
    assert hs[0]==h0 and np.isfinite(list(hs.values())).all()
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
        v,s,m,right,probe=run(d)
        raw=v[:,:,0]>=t
        ceiling=raw[:,:44]&right
        for k,h in hs.items():
            c=confidence(v,k)
            budget[group,k].append((c[:,:44][right],c[:,44:].ravel(),right.size))
            accept=raw&(c>=h)
            hit=accept[:,:44]&right
            if k==0:
                prev=hit
            for scope,n in [('first',1),('all',len(v))]:
                err=accept[:n,44:]
                a=hit[:n]
                counts=dict(correct=a.sum(),known=a.size,plus=a[:,::2].sum(),minus=a[:,1::2].sum(),
                    rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),
                    unknown=err.sum(),absent=err.size,ever=len(set(probe[:n,44:][err])),
                    false_pairs=(s[:n][m[:n]]>=t).sum(),pairs=m[:n].sum())
                prior,=[r for r in archive if r['category']==cat and r['start']==str(angle) and r['scope']==scope]
                for key,val in counts.items():
                    if not k or key in ['rank','false_pairs','pairs']:
                        assert str(val)==prior[key]
                rows.append(dict(group=group,category=cat,start=angle,scope=scope,width=k,t=t,h=h,
                    eligible=ceiling[:n].sum(),gained=(a&~prev[:n]).sum(),lost=(~a&prev[:n]).sum(),**counts))
    assert len(rows)==132
    diagnostic=[]
    for (group,k),items in budget.items():
        good,bad,size=zip(*items)
        a,b=np.concatenate(good),np.concatenate(bad)
        threshold=np.sort(b)[-1-(len(b)-1)//100]
        assert (b>threshold).sum()*100<len(b)
        diagnostic.append(dict(group=group,width=k,correct=(a>threshold).sum(),
                               known=sum(size),unknown=(b>threshold).sum(),absent=len(b)))
    save(ROOT/'peer-check.csv',rows)
    save(ROOT/'peer-budget.csv',diagnostic)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
