"""Development transfer with separate setup, fitting, threshold and test IDs."""
from bitloss import inputs,np,ROOT,save,threadpool_limits
from studio_geometry import record,features
from nuisance import transform,enroll,compare,subset
from hue import score,logistic,gates
from rotation import read
from opposite import result
from turn_input import development_ids

MASK=-1e8


def sample(x,valid):
    n=len(x)
    y=np.zeros((n,22),bool)
    y[np.arange(44),np.arange(44)//2]=True
    keep=valid[:,:22]
    w=np.zeros_like(y,float)
    known=np.arange(n)[:,None]<44
    for sel,mass in [(y,.5),(known&~y,.25),(~known,.25)]:
        use=keep&sel
        assert use.any()
        w[use]=mass/use.sum()
    return x[:,:22][keep],y[keep],w[keep]


def fit(data):
    samples=[]
    for c in sorted(data):
        for x,valid in data[c]:
            a,b,w=sample(x,valid)
            samples.append((a,b,w/len(data[c])))
    return logistic(tuple(map(np.concatenate,zip(*samples))),True)


def catalog():
    data={}
    for i,c,aux,fields,x in inputs():
        data.setdefault(c,[]).append((x,np.ones(x.shape[:2],bool)))
    cal=[]
    for c in data:
        model=fit({k:v for k,v in data.items() if k!=c})
        for x,_ in data[c]:
            s=score(x[:,:22],model)
            cal.append((s[:44],s[44:]))
    return fit(data),gates(cal,.5)


def panel(ref,source,idx,p,v,valid,geometry='shape'):
    a,_=transform(ref,subset(source,idx),4,.5)
    p=p[idx].copy()
    v=v[idx]
    use=valid[idx]
    p[~use]=1
    enroll_ok=use.reshape(-1,4)[:,::2].all(1)
    query_ok=use[1::2]
    m,blob,_=enroll(ref,subset(a,slice(0,None,2)),p[::2])
    r=np.frombuffer(record(blob,v[::2],geometry),'u1').reshape(-1,64).copy()
    if geometry=='shape':
        assert not r[:,58:60].any()
    r[~enroll_ok]=0
    blob=r.tobytes()
    assert len(blob)==64*len(enroll_ok)
    decoded=np.frombuffer(blob,'u1').reshape(-1,64)
    assert np.array_equal(decoded.any(1),enroll_ok)
    padded=decoded.copy()
    padded[:,56:]=0
    raw=compare(m,padded.tobytes(),subset(a,slice(1,None,2)),p[1::2],'control')
    # Invalid records are never eligible. Use neutral cosine placeholders only
    # for computing vectorized features to avoid a square root of a negative.
    tmp=decoded.copy()
    tmp[~enroll_ok,56:58]=128
    x,_=features(raw,tmp.tobytes(),v[1::2],geometry,1,0)
    assert np.isfinite(x).all()
    return x,query_ok[:,None]&enroll_ok[None,:]


def masked(model,data):
    x,valid=data
    s=score(x,model)
    assert np.all(abs(s)<1e5)
    return np.where(valid,s,MASK)


def gallery(s,j):
    ids=(j+np.arange(s.shape[1]))%s.shape[1]
    g,u=ids[:22],ids[22:]
    z=s[(2*ids[:,None]+[0,1]).ravel()][:,g]
    size=int((z>MASK).any(0).sum())
    if size<2:
        z[:]=MASK
    return z[:44],z[44:],size,u


def run():
    cache=np.load(ROOT/'physical.npz')
    ids=cache['ids']
    assert set(ids.ravel())==set(development_ids()) and ids.shape==(3,140)
    p,v,valid=[cache[k] for k in ['p','v','valid']]
    source=read('turn-dev')
    abo,thresholds=catalog()
    rows=[]
    meta=[]
    for i in range(3):
        panels=np.arange(420).reshape(3,140)
        test,train,cal=[panels[(i+j)%3] for j in range(3)]
        refs=train[valid.reshape(-1,4)[train].all(1)][:12]
        train=np.setdiff1d(train,refs)
        assert len(refs)==12 and len(train)==128
        assert len(np.unique(np.r_[refs,test,train,cal]))==420
        def frames(group):
            return (4*group[:,None]+np.arange(4)).ravel()
        ref=subset(source,frames(refs))
        def part(group):
            return panel(ref,source,frames(group),p,v,valid)
        local=fit({'local':[part(train)]})
        calibrate=part(cal)
        evaluation=part(test)
        for role,group in [('setup',refs),('fit',train),('gate',cal),('test',test)]:
            for pos,key in enumerate(group):
                q=valid[4*key:4*key+4]
                meta.append(dict(panel=i,role=role,index=pos,id=ids.ravel()[key],
                                 enrolled=int(q[0]&q[2]),plus=int(q[1]),minus=int(q[3])))
        for mode,model in [('catalog',abo),('recalibrated',abo),('local',local)]:
            t,h=thresholds if mode=='catalog' else gates([gallery(masked(model,calibrate),0)[:2]],.5)
            assert t>MASK and h>MASK
            s=masked(model,evaluation)
            for j in range(140):
                a,b,size,u=gallery(s,j)
                r=result([(a,b)],.5,t,h)
                orig=result([(a,b[2*np.arange(len(u))+u%2])],.5,t,h)
                assert r['correct']==orig['correct'] and r['known']==44 and r['absent']==236
                left,right=np.sort(b,1)[:,-2:].T
                accept=((right>left)&(right>=t)&(right+.5*(right-left)>=h)).reshape(-1,2)
                assert accept.sum()==r['unknown']
                rows.append(dict(mode=mode,panel=i,shift=j,t=t,h=h,size=size,**r,
                                 unavailable_known=int(sum(a[np.arange(44),np.arange(44)//2]==MASK)),
                                 invalid_absent=int(sum((b==MASK).all(1))),
                                 plus_unknown=int(sum(accept[:,0])),minus_unknown=int(sum(accept[:,1])),
                                 either=int(accept.any(1).sum()),original_unknown=orig['unknown'],
                                 original_absent=orig['absent'],original_false_pairs=orig['false_pairs'],
                                 original_pairs=orig['pairs']))
    summary=[]
    for mode in ['catalog','recalibrated','local']:
        for scope in ['first','all']:
            for group in [0,1,2,'pooled']:
                block=[r for r in rows if r['mode']==mode and (scope=='all' or r['shift']==0)
                       and (group=='pooled' or r['panel']==group)]
                d=dict(mode=mode,scope=scope,panel=group,shifts=len(block),min_size=min(a['size'] for a in block),
                       max_size=max(a['size'] for a in block))
                for key in list(block[0])[6:]:
                    d[key]=sum(r[key] for r in block)
                summary.append(d)
                if group=='pooled':
                    print(mode,scope,d)
    for label,data in [('summary',summary),('shifts',rows),('roles',meta)]:
        save(ROOT/('physical-'+label+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
