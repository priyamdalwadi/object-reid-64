"""Run from CameraLab after hetero."""
from hetero import (match,summarize,hashlib,split,coverage,table,read,subset,datasets,np,save,
    ROOT,moments,StandardScaler,scores,threadpool_limits,rotate,ANGLES,fit,normalize,csv,metric)


from dual_gate import combine
from sklearn.linear_model import LogisticRegression


def features(one,two):
    z,f,b=one
    u,g,d=two
    choices,(orig,second,gap,lead)=combine(z,u)
    s,m,c,right,probe=choices['scaled_score']
    n=len(s)
    ids=(np.arange(n)[:,None]+np.arange(22))%n
    r=np.arange(n)[:,None]
    q=2*probe+np.arange(2*n)%2
    top=s.argmax(2)
    win=ids[r,top]
    inputs=[orig,second,gap,lead,lead<=0,np.minimum(lead,0)]
    for logits,parts,intercept,value,margin in [(z,f,b,orig,gap),(u,g,d,second,lead)]:
        scores22=logits[q[:,:,None],ids[:,None,:]]
        other=ids[r,np.where(np.arange(22)==top[:,:,None],-np.inf,scores22).argmax(2)]
        assert (other!=win).all()
        best=parts[q,win]
        diff=best-parts[q,other]
        assert np.allclose(best.sum(2)+intercept,value) and np.allclose(diff.sum(2),margin)
        inputs.extend([best,diff])
    x=np.dstack(inputs)
    assert x.shape==(n,2*n,34) and np.isfinite(x).all()
    return choices['scaled_score'],x


def train_confidence(samples,fold,logs):
    xx,yy=[],[]
    for (_,_,_,right,_),x in samples:
        assert x.shape==(42,84,34)
        valid=x[:,:,2]>0
        xx.append(x[valid])
        yy.append(np.pad(right,((0,0),(0,40)))[valid])
    x,y=np.vstack(xx),np.concatenate(yy)
    scale=StandardScaler().fit(x)
    models={}
    for k in [4,6,34]:
        clf=LogisticRegression(C=1,tol=1e-10,max_iter=2000)
        clf.fit(scale.transform(x)[:,:k],y,sample_weight=np.full(len(y),1/84))
        assert clf.n_iter_[0]<2000
        models['lr'+str(k)]=clf
        logs.append(dict(fold=fold,width=k,valid=len(y),positive=y.sum(),
                         disagreements=(x[:,4]>0).sum(),iterations=clf.n_iter_[0]))
    def predict(item):
        (s,m,c,right,probe),v=item
        out=dict(scaled_score=c,veto=np.where(v[:,:,3]>0,c,-np.inf))
        design=scale.transform(v.reshape(-1,34))
        for arm,clf in models.items():
            score=clf.decision_function(design[:,:clf.n_features_in_]).reshape(c.shape)
            out[arm]=np.where(v[:,:,2]>0,score,-np.inf)
        return {arm:(s,m,score,right,probe) for arm,score in out.items()}
    return predict


def run(features=features,train_confidence=train_confidence,prefix='consensus'):
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    refs=[]
    cal=[fetch(ix[40:80]) for ix in order]
    halves=[{},{}]
    oblique=read('azimuth')
    records=table('azimuth-images')
    manifest=[r for r in records if int(r['degrees'])%90==45]
    ids=[set(),set()]
    for i,cat,ref,d,_ in datasets():
        if i<6:
            continue
        refs.append(ref)
        ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
        names=[manifest[j]['spin'] for j in ix[::4]]
        assert names==[r['spin'] for r in records if r['category']==cat and r['degrees']=='0']
        assert len(names)==len(clean[cat])==len(set(names))
        parts=np.array_split(sorted(range(len(names)),key=lambda j:
            hashlib.sha256(('domain-v1/'+names[j]).encode()).digest()),2)
        for fold,take in enumerate(parts):
            ids[fold].update(names[j] for j in take)
            for angle in ANGLES:
                view=rotate(subset(oblique,ix) if angle%90 else d,angle)
                halves[fold][cat,angle]=subset(view,(4*take[:,None]+np.arange(4)).ravel())
    assert not ids[0]&ids[1] and len(ids[0]|ids[1])==387
    with (ROOT/'fixed-coverage.csv').open() as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==8 and all(r['single']==r['n'] for r in audit)
    assert len(refs)==4 and all(len(v['low'])==48 for v in refs)
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    rows,logs,budget=[],[],[]
    transforms={}
    for key,width in [('low',256),('sig',128)]:
        mu=train[key].mean(0)
        model[key+'_mean']=mu
        p=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
        def pool(views):
            return np.average([moments(normalize((v-mu).astype(float))) for v in views],
                              axis=0,weights=list(map(len,views)))
        source=pool(list(np.split(train[key],6))+[r[key] for r in refs])
        for fold in range(2):
            views=[d[key] for d in halves[1-fold].values()]
            n=len(ids[1-fold])
            assert sum(map(len,views))==16*n
            target=pool(views)
            for arm,c in [('blend',(source+target)/2)]:
                lam,u,ridge=metric(*c)
                transforms[fold,arm,key]=(((u*np.sqrt(lam))@u.T)@p).astype('f')
                logs.append(dict(fold=fold,arm=arm,key=key,extra=0 if arm=='full' else n,
                    ridge=ridge,rank=(lam>1e-8).sum(),effective=lam.sum()**2/(lam@lam)))
    prior=[r for r in table('dual-gate') if r['arm']=='scaled_score']
    roles=[set(v.ravel()) for v in np.split(fam,[40,80],axis=1)]
    assert sum(map(len,roles))==len(set.union(*roles)) and len(roles[-1])==251
    stats,paired={},{}
    fits=[]
    for fold in range(2):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,'blend',key]
        fitted=match(model,train,None,stats)
        calx=[match(model,d,None,stats) for d in cal]
        panels={k:match(model,d,(fold,*k),stats) for k,d in halves[fold].items()}
        def train_head(arm):
            x=fitted[arm]
            scale=StandardScaler().fit(x.reshape(-1,15))
            def design(v):
                return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
            w,_=fit(design(x),'smooth',None)
            def apply(batch):
                v=design(batch[arm])
                a=v[:,:,:15]*w[:15]
                parts=np.stack([a[:,:,cols].sum(2) for cols in
                      [[0],[1],[2,6,10],[3,7,11],[4,8,12],[5,9,13],[14]]],axis=2)
                return v@w,parts,w[-1]
            return apply
        primary=train_head('replace')
        secondary=train_head('scaled')
        def pair(v):
            return features(primary(v),secondary(v))
        samples=[pair(match(model,fetch(ix[80:]),None,stats)) for ix in order]
        classify=train_confidence(samples,fold,fits)
        blocks=[classify(pair(v)) for v in calx]
        p=np.concatenate([b['scaled_score'][0][b['scaled_score'][1]] for b in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823
        tests={k:classify(pair(v)) for k,v in panels.items()}
        for arm in blocks[0]:
            key='scaled_score' if arm=='veto' else arm
            h=np.nextafter(max(b[key][2][:,44:].max() for b in blocks),np.inf)
            assert np.isfinite(h)
            good,bad=[],[]
            for (cat,angle),result in tests.items():
                s,m,c,right,probe=result[arm]
                assert all(result[arm][k] is result['scaled_score'][k] for k in (0,1,3,4))
                valid=np.where(s.max(2)>=t,c,-np.inf)
                good.extend(valid[:,:44][right])
                bad.extend(valid[:,44:].ravel())
                accept=valid>=h
                if arm=='scaled_score':
                    paired[fold,cat,angle]=accept
                prev=paired[fold,cat,angle]
                if arm=='veto':
                    assert not (accept&~prev).any()
                for scope,n in [('first',1),('all',len(s))]:
                    hits=accept[:n,:44]&right[:n]
                    err=accept[:n,44:]
                    row=dict(eligible=((s[:n,:44].max(2)>=t)&right[:n]).sum(),n=len(s),
                        correct=hits.sum(),known=hits.size,plus=hits[:,::2].sum(),minus=hits[:,1::2].sum(),
                        rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),unknown=err.sum(),
                        absent=err.size,ever=len(set(probe[:n,44:][err])),false_pairs=(s[:n][m[:n]]>=t).sum(),
                        pairs=m[:n].sum())
                    r,=[r for r in prior if r['fold']==str(fold) and r['category']==cat
                        and r['start']==str(angle) and r['scope']==scope]
                    assert t==float(r['t']) and all(str(row[k])==r[k] for k in
                            ['rank','eligible','false_pairs','pairs','known','absent'])
                    if arm=='scaled_score':
                        assert h==float(r['h']) and all(str(v)==r[k] for k,v in row.items())
                    a,b=accept[:n],prev[:n]
                    row.update(gained=(a[:,:44]&~b[:,:44]&right[:n]).sum(),
                               lost=(~a[:,:44]&b[:,:44]&right[:n]).sum(),
                               new_false=(a[:,44:]&~b[:,44:]).sum(),
                               prevented=(~a[:,44:]&b[:,44:]).sum())
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,scope=scope,t=t,h=h,**row))
            cut=np.sort(bad)[-1-(len(bad)-1)//100]
            assert (np.array(bad)>cut).sum()*100<len(bad)
            budget.append(dict(fold=fold,arm=arm,correct=(np.array(good)>cut).sum(),
                          known=sum(r['known'] for r in rows if r['fold']==fold and r['arm']==arm
                                    and r['scope']=='all'),unknown=(np.array(bad)>cut).sum(),absent=len(bad)))
    assert len(rows)==320
    save(ROOT/f'{prefix}.csv',rows)
    save(ROOT/f'{prefix}-fit.csv',fits)
    save(ROOT/f'{prefix}-budget.csv',budget)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
