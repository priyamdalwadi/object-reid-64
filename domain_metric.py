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
    full={}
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
                full[cat,angle]=view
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
            for arm,c in [('full',source),('blend',(source+target)/2),('target',target)]:
                lam,u,ridge=metric(*c)
                transforms[fold,arm,key]=(((u*np.sqrt(lam))@u.T)@p).astype('f')
                logs.append(dict(fold=fold,arm=arm,key=key,extra=0 if arm=='full' else n,
                    ridge=ridge,rank=(lam>1e-8).sum(),effective=lam.sum()**2/(lam@lam)))
    suffix={}
    def matrix(d):
        blob=pack(model,d,2)
        assert len(blob)==16*len(d['lab'])
        lab=np.frombuffer(blob,'u1').reshape(-1,64)[:,48:].copy()
        assert np.array_equal(suffix.setdefault(id(d),lab),lab)
        return compare(model,blob,subset(d,slice(1,None,2)))[1]
    prior=[r for r in table('kiss-metric') if r['arm']=='assisted_full']
    splitrows=[r for r in table('domain-winner') if r['training']=='source' and r['model']=='lr2']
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
        if arm=='full':
            for (cat,angle),d in full.items():
                for row in evaluate(design(matrix(d))@w,t,h):
                    r,=[r for r in prior if r['category']==cat and r['start']==str(angle)
                        and r['scope']==row['scope']]
                    assert all(str(v)==r[k] for k,v in row.items())
                    assert t==float(r['t']) and h==float(r['h'])
        audit=[]
        for (cat,angle),d in halves[fold].items():
            z=design(matrix(d))@w
            audit.append(scores(z,0))
            s,_,_,right,_=audit[-1]
            eligible=right&(s[:,:44].max(2)>=t)
            for row in evaluate(z,t,h):
                if arm=='full':
                    r,=[r for r in splitrows if r['fold']==str(fold) and r['category']==cat
                        and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(row[k])==r[k] for k in ['rank','pairs','known','absent'])
                n=1 if row['scope']=='first' else len(s)
                rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,t=t,h=h,
                                 eligible=eligible[:n].sum(),**row))
        budget.append(diagnostic(arm,fold,audit))
    assert len(rows)==192
    save(ROOT/'domain-metric.csv',rows)
    save(ROOT/'domain-metric-spectrum.csv',logs)
    save(ROOT/'domain-metric-budget.csv',budget)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
