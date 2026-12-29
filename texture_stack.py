"""From CameraLab after supplement."""
from supplement import (combine,data,hashlib,split,coverage,table,read,subset,datasets,np,save,
    ROOT,moments,StandardScaler,threadpool_limits,rotate,ANGLES,fit,normalize,csv,metric)


from sklearn.linear_model import LogisticRegression


def head(v):
    scale=StandardScaler().fit(v.reshape(-1,v.shape[-1]))
    def design(v):
        return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
    w,_=fit(design(v),'smooth',None)
    def apply(batch):
        x=design(batch)
        groups=[[0],[1],[2,6,10],[3,7,11],[4,8,12],[5,9,13],[14]]
        if len(w)==19:
            groups.append([15,16,17])
        parts=np.stack([(x[:,:,g]*w[g]).sum(2) for g in groups],2)
        logits=x@w
        assert np.allclose(parts.sum(2)+w[-1],logits)
        return logits,parts
    return apply


def scorer(model,train):
    x,y=data(model,train,'multi')
    primary,pad,multi=head(x),head(y[:,:,:15].copy()),head(y)
    def score(v):
        a,b=data(model,v,'multi')
        z,parts=primary(a)
        u,base=pad(b[:,:,:15].copy())
        l,extra=multi(b)
        results,values=combine(z,u)
        s,m,c,r,p=results['scaled_score']
        alt=combine(z,l)
        h=alt[0]['scaled_score'][2]
        n=len(s)
        ids=(np.arange(n)[:,None]+np.arange(22))%n
        q=2*p+np.arange(2*n)%2
        row=np.arange(n)[:,None]
        win=s.argmax(2)
        runner=np.where(np.arange(22)==win[:,:,None],-np.inf,s).argmax(2)
        j,k=ids[row,win],ids[row,runner]
        features=[values[0],values[2],values[1],alt[1][1]]
        for logits,terms in [(z,parts),(u,base),(l,extra)]:
            best=terms[q,j]
            diff=best-terms[q,k]
            assert np.allclose(diff.sum(2),logits[q,j]-logits[q,k])
            features.extend([best,diff])
        features=np.dstack(features)
        assert features.shape==(n,2*n,48) and np.isfinite(features).all()
        return s,m,c,r,p,h,features
    return score


def sample(blocks):
    xs,ys,ws=[],[],[]
    for s,m,c,right,p,h,x in blocks:
        n=len(s)
        assert (x[:,:,1]>0).all()
        w=np.full(p.shape,18/40/(2*n-44))
        w[:,:44]=1/80
        assert np.allclose(np.bincount(p.ravel(),weights=w.ravel()),1)
        xs.append(x.reshape(-1,48))
        ys.append(np.pad(right,((0,0),(0,2*n-44))).ravel())
        ws.append(w.ravel())
    w=np.concatenate(ws)
    return np.vstack(xs),np.concatenate(ys),w/w.sum()


def learn(pools,fold,name,log):
    x,y,w=[np.concatenate(v) for v in zip(*pools)]
    w*=240/len(pools)
    assert np.isclose(w.sum(),240)
    scale=StandardScaler().fit(x,sample_weight=w)
    models={}
    for k in [4,48]:
        clf=LogisticRegression(C=1,tol=1e-10,max_iter=2000)
        clf.fit(scale.transform(x)[:,:k],y,sample_weight=w)
        assert clf.n_iter_[0]<2000
        arm=name+str(k)
        log.append(dict(fold=fold,arm=arm,rows=len(y),correct=y.sum(),mass=w@y,iterations=clf.n_iter_[0]))
        def predict(block,clf=clf,k=k):
            x=block[-1]
            score=clf.decision_function(scale.transform(x.reshape(-1,48))[:,:k])
            return np.where(x[:,:,1]>0,score.reshape(x.shape[:2]),-np.inf)
        models[arm]=predict
    return models


def run():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    texture=np.load(ROOT/'band-grad.npy')
    thin=np.load(ROOT/'row-warp.npz')['info'][:,0].astype('u1')
    assert texture.shape==(6024,5,4) and len(thin)==6024 and thin.sum()==849
    def attach(d,i):
        assert np.array_equal(d['lab'][:,3::4],texture[i,0])
        lab=np.column_stack([d['lab'],texture[i,3],texture[i,4],thin[i]])
        assert lab.dtype==np.uint8
        return dict(d,lab=lab)
    old=attach(read('opposite'),np.arange(2928))
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    refs=[]
    cal=[fetch(ix[40:80]) for ix in order]
    halves=[{},{}]
    oblique=attach(read('azimuth'),np.arange(4476,6024))
    records=table('azimuth-images')
    manifest=[r for r in records if int(r['degrees'])%90==45]
    ids=[set(),set()]
    for i,cat,ref,d,_ in datasets():
        if i<6:
            continue
        refs.append(ref)
        ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
        d=attach(d,2928+ix)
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
    rows,logs=[],[]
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
            for omit in [None,*clean]:
                views=[d[key] for (cat,_),d in halves[1-fold].items() if cat!=omit]
                assert len(views)==(16 if omit is None else 12)
                lam,u,_=metric(*((source+pool(views))/2))
                transforms[fold,omit,key]=(((u*np.sqrt(lam))@u.T)@p).astype('f')
    prior=[r for r in table('supplement') if r['arm'] in ['pad','multi']]
    roles=[set(v.ravel()) for v in np.split(fam,[40,80],axis=1)]
    assert sum(map(len,roles))==len(set.union(*roles)) and len(roles[-1])==251
    budget=[]
    for fold in range(2):
        def make(omit):
            local=model.copy()
            for key in ['low','sig']:
                local[key+'_proj']=transforms[fold,omit,key]
            return scorer(local,train)
        held=[]
        for cat in clean:
            fn=make(cat)
            held.extend(fn(halves[1-fold][cat,angle]) for angle in ANGLES)
        target=sample(held)
        score=make(None)
        source=sample([score(fetch(ix[80:])) for ix in order])
        models={'pad':lambda v:v[2],'multi':lambda v:v[5]}
        models.update(learn([target],fold,'target',logs))
        models.update(learn([target,source],fold,'mix',logs))
        blocks=list(map(score,cal))
        neg=np.concatenate([b[0][b[1]] for b in blocks])
        t=np.nextafter(np.sort(neg)[-824],np.inf)
        assert len(neg)==411840 and (neg>=t).sum()<=823
        cuts={k:np.nextafter(max(fn(b)[:,44:].max() for b in blocks),np.inf) for k,fn in models.items()}
        tests={key:score(v) for key,v in halves[fold].items()}
        for arm,fn in models.items():
            h=cuts[arm]
            assert np.isfinite(h)
            good,bad=[],[]
            for (cat,angle),block in tests.items():
                s,m,c,right,probe,alt,_=block
                valid=s.max(2)>=t
                confidence=np.where(valid,fn(block),-np.inf)
                accept=confidence>=h
                union=valid&((c>=cuts['pad'])|(alt>=cuts['multi']))
                both=valid&(c>=cuts['pad'])&(alt>=cuts['multi'])
                good.extend(confidence[:,:44][right])
                bad.extend(confidence[:,44:].ravel())
                for scope,n in [('first',1),('all',len(s))]:
                    hits=accept[:n,:44]&right[:n]
                    err=accept[:n,44:]
                    row=dict(eligible=((s[:n,:44].max(2)>=t)&right[:n]).sum(),n=len(s),
                        correct=hits.sum(),known=hits.size,plus=hits[:,::2].sum(),minus=hits[:,1::2].sum(),
                        rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),unknown=err.sum(),
                        absent=err.size,ever=len(set(probe[:n,44:][err])),false_pairs=(s[:n][m[:n]]>=t).sum(),
                        pairs=m[:n].sum())
                    if arm in ['pad','multi']:
                        ref,=[r for r in prior if r['fold']==str(fold) and r['category']==cat and
                            r['start']==str(angle) and r['scope']==scope and r['arm']==arm]
                        assert all(str(val)==ref[k] for k,val in row.items())
                        assert t==float(ref['t']) and h==float(ref['h'])
                    baseline_hits=union[:n,:44]&right[:n]
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,scope=scope,t=t,h=h,
                        rescued=(hits&~baseline_hits).sum(),lost=(baseline_hits&~hits).sum(),
                        new_false=(err&~union[:n,44:]).sum(),both_prevented=(both[:n,44:]&~err).sum(),**row))
            cut=np.sort(bad)[-1-(len(bad)-1)//100]
            assert (np.array(bad)>cut).sum()*100<len(bad)
            budget.append(dict(fold=fold,arm=arm,correct=(np.array(good)>cut).sum(),
                known=sum(r['known'] for r in rows if r['fold']==fold and r['arm']==arm
                    and r['scope']=='all'),unknown=(np.array(bad)>cut).sum(),absent=len(bad)))
    assert len(rows)==384
    save(ROOT/'texture-stack.csv',rows)
    save(ROOT/'texture-stack-fit.csv',logs)
    save(ROOT/'texture-stack-budget.csv',budget)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
