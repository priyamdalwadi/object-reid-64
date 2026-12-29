"""CameraLab after survivor. Gallery-dependent confidence bias."""
from survivor import (head,split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    threadpool_limits,rotate,ANGLES,csv,LogisticRegression,defaultdict)


from record64 import compare


def template(model,design,w,blob):
    a=np.frombuffer(blob,'u1').reshape(-1,64)
    bits=np.unpackbits(a[:,:48],axis=1).astype(float)*2-1
    bits[:,:256]/=16
    bits[:,256:]/=np.sqrt(128)
    n=len(a)
    ids=(np.arange(n)[:,None]+np.arange(22))%n
    dummy={key:np.zeros((n,768),'f') for key in ['low','sig']}
    _,x=compare(model,blob,dict(dummy,lab=a[:,48:]))
    for j,part in enumerate([bits[:,:256],bits[:,256:]]):
        x[:,:,j]=part@part.T
    proxy=design(x)@w
    assert np.allclose(proxy,proxy.T) and np.allclose(x.diagonal(axis1=0,axis2=1)[:2],1)
    left,right=ids[:,:,None],ids[:,None,:]
    local=proxy[left,right]
    peers=left!=right
    assert (peers.sum(2)==21).all() and (x[left,right,-1][peers]>0).all()
    best=np.sort(local[peers].reshape(n,22,21),axis=2)[:,:,-4:]
    return np.dstack([bits[ids],best[:,:,-1],best.mean(2)]).reshape(n*22,-1)


def main():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())

    refs=[ref for i,cat,ref,d,_ in datasets() if i>=6]
    assert len(refs)==4 and all(len(v['low'])==48 for v in refs)
    with (ROOT/'fixed-coverage.csv').open() as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==8 and all(r['single']==r['n'] for r in audit)
    roles=[set(v.ravel()) for v in np.split(fam,[40,80],axis=1)]
    assert sum(map(len,roles))==len(set.union(*roles)) and len(roles[-1])==251
    matcher=head(fetch(order[:,:40]),refs,context=template)
    def run(d):
        v,s,m,right,probe,win,blob=matcher(d)
        assert (v[:,:,1]>0).all()
        assert (((win-np.arange(len(win))[:,None])%len(win))<22).all()
        return v[:,:,0]+.5*v[:,:,1],s,m,right,probe,np.arange(len(win))[:,None]*22+(win-np.arange(len(win))[:,None])%len(win),blob
    training=[run(fetch(ix[80:])) for ix in order]
    a=np.concatenate([c.ravel() for c,*_ in training])
    y=np.concatenate([np.pad(r,((0,0),(0,40))).ravel() for _,_,_,r,*_ in training])
    x=np.vstack([f[w.ravel()] for c,s,m,r,p,w,f in training])
    assert len(a)==len(y)==len(x)==252*84 and y.sum()==11088
    center=a.mean()
    std=a.std()
    scale=StandardScaler().fit(x[:,384:])
    cal=[run(fetch(ix[40:80])) for ix in order]
    pairs=np.concatenate([s[m] for _,s,m,*_ in cal])
    t=np.nextafter(np.sort(pairs)[-1442],np.inf)
    assert len(pairs)==411840 and (pairs>=t).sum()<=1441
    h0=np.nextafter(max(c[:,44:].max() for c,*_ in cal),np.inf)
    archive=[r for r in table('visibility') if r['arm']=='full2' and r['limit']=='1441']
    def design(f):
        return np.column_stack([f[:,:384],scale.transform(f[:,384:])])
    models={}
    for arm,idx in [('global',slice(0)),('density',slice(384,None)),('both',slice(None))]:
        features=np.column_stack([(a-center)/std,design(x)[:,idx]])
        clf=LogisticRegression(C=1,tol=1e-10,max_iter=2000)
        clf.fit(features,y,sample_weight=np.full(len(y),1/84))
        w=clf.coef_[0]
        assert clf.n_iter_[0]<2000 and w[0]>0
        slope=w[0]/std
        intercept=clf.intercept_[0]-center*slope
        def bias(f,idx=idx,w=w,slope=slope):
            return design(f)[:,idx]@(w[1:]/slope)
        h=np.nextafter(max((c+bias(f)[win])[:,44:].max() for c,_,_,_,_,win,f in cal),np.inf)
        assert not any(((c+bias(f)[win])[:,44:]>=h).any() for c,_,_,_,_,win,f in cal)
        if arm=='global':
            assert h==h0
        models[arm]=bias,h,slope,intercept,idx,clf
    test={}
    oblique=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    rows,logs=[],[]
    budget=defaultdict(list)
    for (group,cat,angle),d in test.items():
        c,s,m,right,probe,win,f=run(d)
        raw=s.max(2)>=t
        ceiling=raw[:,:44]&right
        for arm,(bias,h,slope,intercept,idx,clf) in models.items():
            cut=h-bias(f)
            shifted=c+bias(f)[win]
            accept=raw&(c>=cut[win])
            assert np.array_equal(accept,raw&(shifted>=h))
            direct=clf.decision_function(np.column_stack([((c-center)/std).ravel(),
                                                          design(f)[:,idx][win.ravel()]]))
            assert np.array_equal(accept,raw&(direct.reshape(c.shape)>=slope*h+intercept))
            logs.append(dict(arm=arm,category=cat,start=angle,n=len(c),slope=slope,mean=cut.mean(),
                          sd=cut.std(),minimum=cut.min(),maximum=cut.max(),
                          mean_record_sd=np.stack([np.roll(col,k) for k,col in
                              enumerate(cut.reshape(-1,22).T)]).std(0).mean()))
            score=np.where(raw,shifted,-np.inf)
            budget[arm].append((score[:,:44][right],score[:,44:].ravel(),right.size))
            hit=accept[:,:44]&right
            if arm=='global':
                prev=hit
                assert np.array_equal(accept,raw&(c>=h0))
            for scope,n in [('first',1),('all',len(c))]:
                err=accept[:n,44:]
                a=hit[:n]
                counts=dict(correct=a.sum(),known=a.size,plus=a[:,::2].sum(),minus=a[:,1::2].sum(),
                    rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),
                    unknown=err.sum(),absent=err.size,ever=len(set(probe[:n,44:][err])),
                    false_pairs=(s[:n][m[:n]]>=t).sum(),pairs=m[:n].sum())
                prior,=[r for r in archive if r['category']==cat and r['start']==str(angle) and r['scope']==scope]
                assert t==float(prior["t"]) and ceiling[:n].sum()==int(prior["eligible"])
                assert all(str(counts[k])==prior[k] for k in ['rank','pairs','false_pairs'])
                rows.append(dict(arm=arm,category=cat,start=angle,scope=scope,t=t,h=h,
                    eligible=ceiling[:n].sum(),gained=(a&~prev[:n]).sum(),lost=(~a&prev[:n]).sum(),**counts))
    assert len(rows)==96
    diagnostic=[]
    for arm,items in budget.items():
        good,bad,size=zip(*items)
        a,b=np.concatenate(good),np.concatenate(bad)
        threshold=np.sort(b)[-1-(len(b)-1)//100]
        assert (b>threshold).sum()*100<len(b)
        diagnostic.append(dict(arm=arm,correct=(a>threshold).sum(),
                               known=sum(size),unknown=(b>threshold).sum(),absent=len(b)))
    save(ROOT/'neighbor-bias.csv',rows)
    save(ROOT/'neighbor-bias-budget.csv',diagnostic)
    save(ROOT/'neighbor-bias-spread.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
