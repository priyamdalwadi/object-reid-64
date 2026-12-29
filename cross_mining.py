"""From CameraLab after domain_winner and kiss_metric."""
import hashlib
from mask_energy import diagnostic
from kiss_metric import (split,coverage,table,read,subset,datasets,np,save,ROOT,moments,
    StandardScaler,scores,evaluate,threadpool_limits,rotate,ANGLES,fit,compare,normalize,pack,csv)


def metric(a,b):
    eye=np.eye(768)
    ridge=np.trace(a+b)/1536
    m=np.linalg.inv(a+ridge*eye)-np.linalg.inv(b+ridge*eye)
    eig,u=np.linalg.eigh((m+m.T)/2)
    positive=np.maximum(eig,0)
    lam=positive/positive.mean()
    assert np.isfinite(lam).all() and np.isclose(lam.sum(),768)
    return lam,u,ridge


def run():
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
    mining=[]
    keys=['low','sig']
    for key,width in zip(keys,[256,128]):
        model[key+'_mean']=train[key].mean(0)
        model[key+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')

    def pool(items,key,label):
        other=keys[1-keys.index(key)]
        parts=[]
        weights=[]
        for label_id,views,families in items:
            n=len(families)
            truth=np.arange(2*n)//2
            counts={cue:np.zeros((n,n),int) for cue in ['lab','other']}
            missing=0
            ties=dict.fromkeys(counts,0)
            for d in views:
                def unit(k):
                    return normalize((d[k]-model[k+'_mean']).astype(float))
                def pair(v):
                    return v[1::2],normalize(v[::2].reshape(n,2,-1).mean(1))
                v=unit(key)
                q,g=pair(v)
                x,y=pair(unit(other))
                blob=pack(model,d,2)
                z=compare(model,blob,subset(d,slice(1,None,2)))[1]
                prob=d['lab'][1::2].reshape(2*n,1,4,4).astype(float)
                code=np.frombuffer(blob,'u1').reshape(n,64)[:,48:].reshape(1,n,4,4)
                valid=(prob[:,:,:,0]>0)&(code[:,:,:,0]>0)
                fraction=valid.mean(2)
                missing+=(fraction<1).sum()
                dist=np.where(valid[...,None],np.log1p(abs(prob-code)),np.log(256)).mean(2)
                assert np.allclose(dist,z[:,:,2:6]*fraction[...,None]+(1-fraction[...,None])*np.log(256))
                pos,neg=moments(v)
                row=[pos,neg]
                for cue,score in [('lab',-dist.sum(2)),('other',x@y.T)]:
                    score[np.arange(2*n),truth]=-np.inf
                    order=np.argsort(-score,axis=1,kind='stable')
                    best=order[:,:4]
                    assert (best!=truth[:,None]).all()
                    r=np.arange(2*n)
                    ties[cue]+=(score[r,order[:,3]]==score[r,order[:,4]]).sum()
                    np.add.at(counts[cue],(truth[:,None],best),1)
                    delta=(q[:,None]-g[best]).reshape(8*n,-1)
                    row.append(delta.T@delta/(8*n))
                parts.append(row)
                weights.append(4*n)
            for cue,c in counts.items():
                assert (c.sum(1)==8*len(views)).all() and not c.diagonal().any()
                ii,jj=np.nonzero(c)
                mining.append(dict(pool=label,panel=label_id,key=key,cue=cue,n=n,starts=len(views),
                    selections=c.sum(),distinct=len(ii),repeated=(c>1).sum(),peak=c.max(),
                    rival_families=len(set(families[j] for j in jj)),
                    same_family=sum(c[i,j] for i,j in zip(ii,jj) if families[i]==families[j]),
                    ties=ties[cue],partial=missing))
        return np.average(parts,axis=0,weights=weights)

    original=[(i,[subset(train,slice(160*i,160*i+160))],fam[i,:40]) for i in range(6)]
    original.extend((6+i,[ref],range(12)) for i,ref in enumerate(refs))
    for key in keys:
        source=pool(original,key,'source')
        p=model[key+'_proj']
        for fold in range(2):
            data=halves[1-fold]
            panels=[(cat,[data[cat,a] for a in ANGLES],range(len(data[cat,0]['lab'])//4))
                    for cat in clean]
            assert sum(len(f) for _,_,f in panels)==len(ids[1-fold])
            target=pool(panels,key,str(fold))
            pos,neg,lab,neural=(source+target)/2
            for arm,b in [('blend',neg),('half_lab',(neg+lab)/2),
                          ('half_other',(neg+neural)/2),('lab',lab)]:
                lam,u,ridge=metric(pos,b)
                transforms[fold,arm,key]=(((u*np.sqrt(lam))@u.T)@p).astype('f')
                logs.append(dict(fold=fold,arm=arm,key=key,ridge=ridge,
                                 rank=(lam>1e-8).sum(),effective=lam.sum()**2/(lam@lam)))
    suffix={}
    def matrix(d):
        blob=pack(model,d,2)
        assert len(blob)==16*len(d['lab'])
        lab=np.frombuffer(blob,'u1').reshape(-1,64)[:,48:].copy()
        assert np.array_equal(suffix.setdefault(id(d),lab),lab)
        return compare(model,blob,subset(d,slice(1,None,2)))[1]
    splitrows=[r for r in table('domain-metric') if r['arm']=='blend']
    for fold,arm in dict.fromkeys(k[:2] for k in transforms):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,arm,key]
        x=matrix(train)
        calibration=list(map(matrix,cal))
        scale=StandardScaler().fit(x.reshape(-1,15))
        def design(v):
            return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'smooth',None)
        blocks=[scores(design(v)@w,0) for v in calibration]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        audit=[]
        for (cat,angle),d in halves[fold].items():
            z=design(matrix(d))@w
            audit.append(scores(z,0))
            s,_,_,right,_=audit[-1]
            eligible=right&(s[:,:44].max(2)>=t)
            for row in evaluate(z,t,h):
                if arm=='blend':
                    r,=[r for r in splitrows if r['fold']==str(fold) and r['category']==cat
                        and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(v)==r[k] for k,v in row.items())
                    assert t==float(r['t']) and h==float(r['h'])
                n=1 if row['scope']=='first' else len(s)
                rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,t=t,h=h,
                                 eligible=eligible[:n].sum(),**row))
        budget.append(diagnostic(arm,fold,audit))
    assert len(rows)==256
    save(ROOT/'cross-mining-stats.csv',mining)
    save(ROOT/'cross-mining.csv',rows)
    save(ROOT/'cross-mining-spectrum.csv',logs)
    save(ROOT/'cross-mining-budget.csv',budget)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
