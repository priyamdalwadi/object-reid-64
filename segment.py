"""From CameraLab after domain_winner and kiss_metric."""
import hashlib
from mask_energy import diagnostic
from kiss_metric import (split,coverage,table,read,subset,datasets,np,save,ROOT,moments,
    StandardScaler,scores,evaluate,threadpool_limits,rotate,ANGLES,fit,compare,normalize,pack,csv)


def metric(a,b):
    eye=np.eye(len(a))
    ridge=np.trace(a+b)/(2*len(a))
    m=np.linalg.inv(a+ridge*eye)-np.linalg.inv(b+ridge*eye)
    eig,u=np.linalg.eigh((m+m.T)/2)
    positive=np.maximum(eig,0)
    lam=positive/positive.mean()
    assert np.isfinite(lam).all() and np.isclose(lam.sum(),len(a))
    return lam,u,ridge


LEVELS=np.array([0,1,2,4,8,16,32,64])


def encode(v):
    a,b=v[::4].reshape(-1,4,4).astype(float),v[2::4].reshape(-1,4,4)
    ok=(a[:,:,:1]>0)&(b[:,:,:1]>0)
    delta=np.where(ok,(a-b)/2,0).reshape(-1,16)
    indices=abs(abs(delta[:,:,None])-LEVELS).argmin(2)
    signs=np.sign(delta)*(indices>0)
    first=signs[np.arange(len(v)//4),(indices>0).argmax(1)]
    signs*=np.where(first<0,-1,1)[:,None]
    digits=(indices+8*(signs<0)).astype('u1')
    raw=16*digits[:,::2]+digits[:,1::2]
    assert np.array_equal(decode(raw),signs*LEVELS[indices])
    return raw,(abs(delta)>64).sum(),(~ok).sum()


def decode(raw):
    idx=np.stack([raw>>4,raw&15],axis=2).reshape(-1,16)
    return LEVELS[idx&7]*np.where(idx>=8,-1,1)


def match(model,d,info,stats):
    blob=pack(model,d,2)
    rec=np.frombuffer(blob,'u1').reshape(-1,64)
    assert len(blob)==16*len(d['lab'])
    q=subset(d,slice(1,None,2))
    full=compare(model,blob,q)[1]
    coded=rec.copy()
    coded[:,24:32]=0
    def shortened(packed):
        buf=np.frombuffer(packed,'u1').reshape(-1,64)
        assert np.array_equal(buf[:,:24],rec[:,:24]) and np.array_equal(buf[:,32:],rec[:,32:])
        x=compare(model,packed,q)[1]
        bits=2*np.unpackbits(buf[:,:24],axis=1).astype(float)-1
        z=normalize(normalize(q['low']-model['low_mean'])@model['low_proj'][:,:192])
        x[:,:,0]=z.astype(float)@bits.T/np.sqrt(192)
        return x
    pad=shortened(coded.tobytes())
    raw,sat,missing=encode(d['lab'])
    rev=subset(d,(4*np.arange(len(rec))[:,None]+[2,1,0,3]).ravel())
    assert np.array_equal(raw,encode(rev['lab'])[0]) and pack(model,rev,2)==blob
    coded[:,24:32]=raw
    stored=coded.tobytes()
    base=shortened(stored)
    assert np.array_equal(base,pad)
    buf=np.frombuffer(stored,'u1').reshape(-1,64)
    step=decode(buf[:,24:32]).reshape(-1,4,4)
    g=buf[:,48:].reshape(-1,4,4)
    y=q['lab'].reshape(-1,4,4).astype(float)
    valid=(g[None,:,:,0]>0)&(y[:,None,:,0]>0)
    n=valid.sum(2)
    assert n.min()>0
    best=np.full(n.shape,np.inf)
    coef=np.zeros(n.shape)
    selected=np.zeros_like(base[:,:,2:14])
    for alpha in [0,.25,-.25,.5,-.5,.75,-.75,1.,-1.]:
        distances=np.log1p(abs(y[:,None]-np.clip(g+alpha*step,1,255)[None]))
        avg=np.where(valid[...,None],distances,0).sum(2)/n[...,None]
        score=avg.sum(2)
        change=score<best
        best[change]=score[change]
        coef[change]=alpha
        selected[change,:4]=avg[change]
        vals=np.sort(np.where(valid[change][:,:,None],distances[change],np.inf),axis=1)
        for i,f in enumerate([.5,.75]):
            idx=np.rint((n[change]-1)*f).astype(int)
            selected[change,4+4*i:8+4*i]=vals[np.arange(len(vals)),idx]
        if alpha==0:
            assert np.array_equal(selected,base[:,:,2:14])
    gains=base[:,:,2:6]-selected[:,:,:4]
    gain=gains.sum(2)
    assert gain.min()>-1e-10
    replacement=base.copy()
    replacement[:,:,2:14]=selected
    extra=np.dstack([base,gains,abs(coef)])
    if info:
        same=np.arange(len(y))[:,None]//2==np.arange(len(g))
        fold,cat,angle=info
        for role,m in [('mate',same),('other',~same)]:
            stats.append(dict(fold=fold,category=cat,start=angle,role=role,n=m.sum(),records=len(g),
                              saturated=sat,missing=missing,center=(coef[m]==0).sum(),
                              endpoint=(abs(coef[m])==1).sum(),gain=gain[m].sum()))
    return dict(blend=full,pad=pad,replace=replacement,append=extra)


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
    prior=[r for r in table('domain-metric') if r['arm']=='blend']
    stats=[]
    for fold in range(2):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,'blend',key]
        fitted=match(model,train,None,stats)
        calx=[match(model,d,None,stats) for d in cal]
        panels={k:match(model,d,(fold,*k),stats) for k,d in halves[fold].items()}
        for arm,x in fitted.items():
            calibration=[v[arm] for v in calx]
            scale=StandardScaler().fit(x.reshape(-1,x.shape[-1]))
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
                z=design(panels[cat,angle][arm])@w
                audit.append(scores(z,0))
                s,_,_,right,_=audit[-1]
                eligible=right&(s[:,:44].max(2)>=t)
                for row in evaluate(z,t,h):
                    if arm=='blend':
                        r,=[r for r in prior if r['fold']==str(fold) and r['category']==cat
                            and r['start']==str(angle) and r['scope']==row['scope']]
                        assert all(str(v)==r[k] for k,v in row.items())
                        assert t==float(r['t']) and h==float(r['h'])
                    n=1 if row['scope']=='first' else len(s)
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,t=t,h=h,
                                     eligible=eligible[:n].sum(),**row))
            budget.append(diagnostic(arm,fold,audit))
    assert len(rows)==256 and len(stats)==64
    save(ROOT/'segment.csv',rows)
    save(ROOT/'segment-choices.csv',stats)
    save(ROOT/'segment-budget.csv',budget)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
