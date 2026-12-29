"""Run in CameraLab after segment."""
from segment import (hashlib,diagnostic,split,coverage,table,read,subset,datasets,np,save,ROOT,moments,
    StandardScaler,scores,evaluate,threadpool_limits,rotate,ANGLES,fit,compare,normalize,pack,csv,
    metric,encode,decode)
from scipy.special import softmax,entr


def match(model,d,info,stats):
    blob=pack(model,d,2)
    rec=np.frombuffer(blob,'u1').reshape(-1,64)
    assert len(blob)==16*len(d['lab'])
    q=subset(d,slice(1,None,2))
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
    grid=np.array([0,.25,-.25,.5,-.5,.75,-.75,1.,-1.])
    values=[]
    for alpha in grid:
        delta=np.log1p(abs(y[:,None]-np.clip(g+alpha*step,1,255)[None]))
        avg=np.where(valid[...,None],delta,0).sum(2)/n[...,None]
        vals=np.sort(np.where(valid[...,None],delta,np.inf),axis=2)
        parts=[avg]
        for f in [.5,.75]:
            idx=np.rint((n-1)*f).astype(int)
            parts.append(np.take_along_axis(vals,idx[:,:,None,None],axis=2)[:,:,0])
        values.append(np.dstack(parts))
    v=np.stack(values)
    assert np.array_equal(v[0],base[:,:,2:14])
    assert np.isfinite(v).all()
    dist=v[:,:,:,:4].sum(3)
    out={'pad':pad}
    for arm,pen,soft in [('replace',0,False),('shrink',.5,False),
                         ('soft',0,True),('soft_shrink',.5,True),('learn',0,False)]:
        cost=dist+pen*grid[:,None,None]**2
        if soft:
            weights=softmax(-4*cost,axis=0)
        else:
            weights=(cost.argmin(0)==np.arange(9)[:,None,None]).astype(float)
        assert np.allclose(weights.sum(0),1)
        strength=(weights*abs(grid[:,None,None])).sum(0)
        x=base.copy()
        x[:,:,2:14]=(weights[:,:,:,None]*v).sum(0)
        out[arm]=np.dstack([x,strength]) if arm=='learn' else x
        if info:
            stats[info,arm]=(strength,weights[-2:].sum(0),entr(weights).sum(0),abs(step).mean((1,2)))
    return out


def summarize(info,arm,stats,block,t,h):
    s,_,c,right,probe=block
    strength,endpoint,entropy,spread=stats[info,arm]
    ng=len(s)
    i=2*probe+np.arange(2*ng)%2
    j=(np.arange(ng)[:,None]+s.argmax(2))%ng
    decision=(s.max(2)>=t)&(c>=h)
    assert np.array_equal(right,(j[:,:44]==probe[:,:44])&np.isfinite(c[:,:44]))
    decision[:,:44]&=right
    j[:,:44]=probe[:,:44]
    total=0
    for role,sl in [('mate',slice(0,44)),('unknown',slice(44,None))]:
        for hi in [False,True]:
            for ok in [False,True]:
                mask=((spread[j[:,sl]]>=2)==hi)&(decision[:,sl]==ok)
                index=i[:,sl][mask],j[:,sl][mask]
                total+=mask.sum()
                yield dict(fold=info[0],category=info[1],start=info[2],arm=arm,role=role,
                     high=int(hi),accepted=int(ok),n=mask.sum(),strength=strength[index].sum(),
                     endpoint=endpoint[index].sum(),entropy=entropy[index].sum())
    assert total==probe.size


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
    prior=[r for r in table('segment') if r['arm'] in ['pad','replace']]
    stats={}
    winners=[]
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
                if arm!='pad':
                    winners.extend(summarize((fold,cat,angle),arm,stats,audit[-1],t,h))
                s,_,_,right,_=audit[-1]
                eligible=right&(s[:,:44].max(2)>=t)
                for row in evaluate(z,t,h):
                    if arm in ['pad','replace']:
                        r,=[r for r in prior if r['arm']==arm and r['fold']==str(fold) and r['category']==cat
                            and r['start']==str(angle) and r['scope']==row['scope']]
                        assert all(str(v)==r[k] for k,v in row.items())
                        assert t==float(r['t']) and h==float(r['h'])
                    n=1 if row['scope']=='first' else len(s)
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,t=t,h=h,
                                     eligible=eligible[:n].sum(),**row))
            budget.append(diagnostic(arm,fold,audit))
    assert len(rows)==384 and len(winners)==1280
    save(ROOT/'mixture.csv',rows)
    save(ROOT/'mixture-winners.csv',winners)
    save(ROOT/'mixture-budget.csv',budget)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
