"""Winner-only cue agreement on ABO development galleries."""
from sklearn.linear_model import LogisticRegression
from cue_ablation import (split,coverage,table,read,subset,datasets,np,save,ROOT,fit,GROUPS,
                          StandardScaler,scores,threadpool_limits,encoder,rotate,ANGLES)


def head(train,ref=None):
    enc=encoder(train)
    x=enc(train)
    scale=StandardScaler().fit(x.reshape(-1,15))
    def design(v):
        return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
    if ref is None:
        w,_=fit(design(x),'smooth',None)
    else:
        w=np.array([float(ref['w'+str(i)]) for i in range(16)])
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
        terms=np.dstack([(a[:,:,ix]*w[ix]).sum(2) for ix in GROUPS.values()])
        leader=terms[q,win]
        assert np.allclose(leader.sum(2)+w[-1],best)
        rival=terms[q,runner]
        other=terms[q[:,:,None],ids[:,None,:]]
        other[r,np.arange(2*n),top]=-np.inf
        strongest=other.max(2)
        assert np.all(strongest>=rival)
        features=np.dstack([best,gap,leader,leader-rival,leader-strongest])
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
    X,Y=[],[]
    for omit in [[0,1,2],[3],[4],[5]]:
        keep=np.setdiff1d(np.arange(6),omit)
        assert not set(fam[keep,:40].ravel())&set(fam[omit,:40].ravel())
        run=head(fetch(order[keep,:40]))
        for i in omit:
            for angle in ANGLES:
                d=subset(ob,slice(160*i,160*i+160)) if angle%90 else fetch(order[i,:40])
                v,_,_,right,probe=run(rotate(d,angle))
                assert (np.bincount(probe.ravel())==80).all()
                X.append(v.reshape(-1,20))
                Y.append(np.pad(right,((0,0),(0,36))).ravel())
    x,y=np.vstack(X),np.concatenate(Y)
    assert len(x)==len(y)==76800
    print('training',y.sum(),len(y),'constant',np.flatnonzero(np.ptp(x,axis=0)==0),flush=True)
    scale=StandardScaler().fit(x)
    models={}
    for k in [2,20]:
        clf=LogisticRegression(C=1,max_iter=2000,tol=1e-10)
        clf.fit(scale.transform(x)[:,:k],y,sample_weight=np.full(len(y),1/320))
        assert clf.n_iter_[0]<2000
        models[k]=clf
    def confidence(v,k):
        if k:
            c=models[k].decision_function(scale.transform(v.reshape(-1,20))[:,:k]).reshape(v.shape[:2])
        else:
            c=v[:,:,0]+.5*v[:,:,1]
        return np.where(v[:,:,1]>0,c,-np.inf)
    ref,=[r for r in table('pose-fold-fit') if r['fit']==r['cal']=='1']
    run=head(fetch(order[:,:40]),ref)
    t=float(ref['t'])
    cal=[run(fetch(ix[40:80])) for ix in order]
    assert sum((s[m]>=t).sum() for _,s,m,*_ in cal)==int(ref['pairs'])
    hs={k:np.nextafter(max(confidence(v,k)[:,44:].max() for v,*_ in cal),np.inf) for k in [0,2,20]}
    assert hs[0]==float(ref['h']) and np.isfinite(list(hs.values())).all()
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
    for (group,cat,angle),d in test.items():
        v,s,m,right,probe=run(d)
        raw=v[:,:,0]>=t
        ceiling=raw[:,:44]&right
        for k,h in hs.items():
            c=confidence(v,k)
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
                prior,=[r for r in table('pose-fold') if r['fit']==r['cal']=='1' and
                        r['category']==cat and r['start']==str(angle) and r['scope']==scope]
                for key,val in counts.items():
                    if not k or key in ['rank','false_pairs','pairs']:
                        assert str(val)==prior[key]
                rows.append(dict(group=group,category=cat,start=angle,scope=scope,width=k,t=t,h=h,
                    eligible=ceiling[:n].sum(),gained=(a&~prev[:n]).sum(),lost=(~a&prev[:n]).sum(),**counts))
    assert len(rows)==132
    save(ROOT/'cue-vote.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
