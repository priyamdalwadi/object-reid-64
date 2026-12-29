"""CameraLab after band_grad, row_warp and dual_gate."""
from dual_gate import combine
from segment import (hashlib,diagnostic,split,coverage,table,read,subset,datasets,np,save,ROOT,moments,
    StandardScaler,scores,evaluate,threadpool_limits,rotate,ANGLES,fit,compare,normalize,pack,csv,
    metric,encode,decode)

def data(model,aug,arm):
    d=dict(aug,lab=aug['lab'][:,:16])
    width=192 if arm=='full' else 160
    offset=16 if arm.startswith('relative') else 20
    field=aug['lab'][:,offset:offset+4]
    blob=pack(model,d,2)
    rec=np.frombuffer(blob,'u1').reshape(-1,64)
    assert len(blob)==16*len(d['lab'])
    q=subset(d,slice(1,None,2))
    coded=rec.copy()
    coded[:,20:32]=0
    if width==192:
        coded[:,20:24]=rec[:,20:24]
    elif arm!='pad':
        pair=field[::2].reshape(-1,2,4)
        coded[:,20:24]=np.rint(pair.sum(1)/np.maximum(1,(pair>0).sum(1))).astype('u1')
    def shortened(packed):
        buf=np.frombuffer(packed,'u1').reshape(-1,64)
        assert np.array_equal(buf[:,:width//8],rec[:,:width//8]) and np.array_equal(buf[:,32:],rec[:,32:])
        x=compare(model,packed,q)[1]
        bits=2*np.unpackbits(buf[:,:width//8],axis=1).astype(float)-1
        z=normalize(normalize(q['low']-model['low_mean'])@model['low_proj'][:,:width])
        x[:,:,0]=z.astype(float)@bits.T/np.sqrt(width)
        return x
    pad=shortened(coded.tobytes())
    raw,sat,missing=encode(d['lab'])
    rev=subset(d,(4*np.arange(len(rec))[:,None]+[2,1,0,3]).ravel())
    assert np.array_equal(raw,encode(rev['lab'])[0]) and pack(model,rev,2)==blob
    coded[:,24:32]=raw
    stored=coded.tobytes()
    assert len(stored)==64*len(rec)
    if arm=='pad':
        assert not coded[:,20:24].any()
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
    scale=abs(step)[None]
    err=abs(y[:,None]-np.clip(g[None]+coef[:,:,None,None]*step[None],1,255))
    def average(v):
        return np.where(valid[...,None],v,0).sum(2)/n[...,None]
    raw=np.log1p(err)
    adjusted=np.log1p(err/(1+scale))
    assert np.all((scale!=0)|(adjusted==raw)) and np.all(adjusted<=raw)
    assert np.array_equal(average(raw),selected[:,:,:4])
    scaled=replacement.copy()
    scaled[:,:,2:6]=average(adjusted)
    vals=np.sort(np.where(valid[...,None],adjusted,np.inf),axis=2)
    for i,f in enumerate([.5,.75]):
        idx=np.rint((n-1)*f).astype(int)
        scaled[:,:,6+i*4:10+i*4]=np.take_along_axis(vals,idx[:,:,None,None],axis=2)[:,:,0]
    assert np.all(scaled[:,:,2:14]<=selected)
    if arm in ['pad','full']:
        return replacement,scaled
    a,b=field[1::2,None].astype(float),buf[None,:,20:24]
    assert np.array_equal(valid,(a>0)&(b>0))
    delta=np.log1p(abs(a-b))
    vals=np.sort(np.where(valid,delta,np.inf),axis=2)
    extra=[np.where(valid,delta,0).sum(2)/n]
    for f in [.5,.75]:
        idx=np.rint((n-1)*f).astype(int)
        extra.append(np.take_along_axis(vals,idx[:,:,None],axis=2)[:,:,0])
    return (np.dstack([replacement,*extra]) if arm.endswith('both') else replacement,
            np.dstack([scaled,*extra]))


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
    controls={}
    strata=[]

    for fold in range(2):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,'blend',key]
        for arm in ['full','pad','relative','relative_both','multi','multi_both']:
            x=data(model,train,arm)
            def train_head(v):
                scale=StandardScaler().fit(v.reshape(-1,v.shape[-1]))
                def design(v):
                    return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
                w,_=fit(design(v),'smooth',None)
                return lambda a:design(a)@w
            primary,secondary=map(train_head,x)
            def pair(v):
                a,b=data(model,v,arm)
                return combine(primary(a),secondary(b))[0]['scaled_score']
            blocks=list(map(pair,cal))
            p=np.concatenate([s[m] for s,m,*_ in blocks])
            t=np.nextafter(np.sort(p)[-824],np.inf)
            h=np.nextafter(max(b[2][:,44:].max() for b in blocks),np.inf)
            assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
            good,bad=[],[]
            for (cat,angle),v in halves[fold].items():
                s,m,c,right,probe=pair(v)
                valid=np.where(s.max(2)>=t,c,-np.inf)
                good.extend(valid[:,:44][right])
                bad.extend(valid[:,44:].ravel())
                accept=valid>=h
                hit=accept.copy()
                hit[:,:44]&=right
                leader=s.argmax(2)
                if arm in ['full','pad']:
                    controls[fold,cat,angle,arm]=s,t,hit
                if arm in ['relative','multi']:
                    orig,cut,_=controls[fold,cat,angle,'pad']
                    assert np.array_equal(s,orig) and cut==t
                idx=2*probe+np.arange(probe.shape[1])%2
                narrow=v['lab'][1::2,24][idx]
                for label in ['full','pad']:
                    if (fold,cat,angle,label) not in controls:
                        continue
                    original,_,prev=controls[fold,cat,angle,label]
                    switched=original.argmax(2)!=leader
                    for role,sl in [('known',slice(0,44)),('absent',slice(44,None))]:
                        for flag in [0,1]:
                            mask=narrow[:,sl]==flag
                            def count(z):
                                return (mask&z[:,sl]).sum()
                            strata.append(dict(fold=fold,category=cat,start=angle,arm=arm,control=label,
                                role=role,thin=flag,n=mask.sum(),hits=count(hit),switches=count(switched),
                                gained=count(hit&~prev),lost=count(prev&~hit),
                                changed_gain=count(hit&~prev&switched),changed_loss=count(prev&~hit&switched)))
                for scope,n in [('first',1),('all',len(s))]:
                    hits=accept[:n,:44]&right[:n]
                    err=accept[:n,44:]
                    row=dict(eligible=((s[:n,:44].max(2)>=t)&right[:n]).sum(),n=len(s),
                        correct=hits.sum(),known=hits.size,plus=hits[:,::2].sum(),minus=hits[:,1::2].sum(),
                        rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),unknown=err.sum(),
                        absent=err.size,ever=len(set(probe[:n,44:][err])),false_pairs=(s[:n][m[:n]]>=t).sum(),
                        pairs=m[:n].sum())
                    if arm=='full':
                        r,=[r for r in prior if r['fold']==str(fold) and r['category']==cat
                            and r['start']==str(angle) and r['scope']==scope]
                        assert h==float(r['h']) and t==float(r['t']) and all(str(v)==r[k] for k,v in row.items())
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,scope=scope,t=t,h=h,**row))
            cut=np.sort(bad)[-1-(len(bad)-1)//100]
            assert (np.array(bad)>cut).sum()*100<len(bad)
            budget.append(dict(fold=fold,arm=arm,correct=(np.array(good)>cut).sum(),
                          known=sum(r['known'] for r in rows if r['fold']==fold and r['arm']==arm
                                    and r['scope']=='all'),unknown=(np.array(bad)>cut).sum(),absent=len(bad)))
    assert len(rows)==384 and len(strata)==1408
    save(ROOT/'supplement.csv',rows)
    save(ROOT/'supplement-paired.csv',strata)
    save(ROOT/'supplement-budget.csv',budget)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
