"""From CameraLab after dual_gate."""
from dual_gate import combine,prepare
from selective import head
from hetero import match as original
from segment import (hashlib,diagnostic,split,coverage,table,read,subset,datasets,np,save,ROOT,moments,
    StandardScaler,scores,evaluate,threadpool_limits,rotate,ANGLES,fit,compare,normalize,pack,csv,
    metric,encode,decode)

GRID=np.array([0,.25,-.25,.5,-.5,.75,-.75,1.,-1.])


def path(cost,lam):
    penalty=lam*abs(GRID[:,None]-GRID)
    value=cost[:,0]
    prev=[]
    rows=np.arange(len(cost))
    for b in range(1,4):
        options=value[:,:,None]+penalty
        parent=options.argmin(1)
        prev.append(parent)
        value=cost[:,b]+options.min(1)
    idx=value.argmin(1)
    chain=[idx]
    for parent in reversed(prev):
        chain.append(parent[rows,chain[-1]])
    a=GRID[np.stack(chain[::-1],1)]
    variation=abs(np.diff(a,axis=1)).sum(1)
    best=value[rows,idx]
    assert np.allclose(best,np.take_along_axis(cost,np.stack(chain[::-1],1)[:,:,None],2)
                       .sum(1).ravel()+lam*variation)
    assert np.all(best<=cost.sum(1).min(1)+1.e-10)
    if lam==0:
        assert np.allclose(best,cost.min(2).sum(1))
    if lam==512:
        assert not variation.any() and np.allclose(best,cost.sum(1).min(1))
    return a,variation


def match(model,d):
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

    control=original(model,d,None,{})
    yield 'global',control['replace'],control['scaled'],0.
    cost=np.empty((*valid.shape,len(GRID)))
    for j,alpha in enumerate(GRID):
        err=abs(y[:,None]-np.clip(g+alpha*step,1,255)[None])
        cost[...,j]=np.where(valid,np.log1p(err).sum(3),0)
    # Missing bands have zero cost for every state. Linear transitions bridge gaps.
    flat=cost.reshape(-1,4,9)
    path(flat[:2048],512)
    for lam in [0,1,4]:
        a,tv=path(flat,lam)
        err=abs(y[:,None]-np.clip(g[None]+a.reshape(*valid.shape,1)*step[None],1,255))
        def features(delta):
            z=base.copy()
            v=np.log1p(delta)
            z[:,:,2:6]=np.where(valid[...,None],v,0).sum(2)/n[...,None]
            vals=np.sort(np.where(valid[...,None],v,np.inf),axis=2)
            for i,f in enumerate([.5,.75]):
                idx=np.rint((n-1)*f).astype(int)
                z[:,:,6+i*4:10+i*4]=np.take_along_axis(vals,idx[:,:,None,None],axis=2)[:,:,0]
            return z
        yield 'tv'+str(lam),features(err),features(err/(1+abs(step)[None])),tv.mean()


def run():
    model,transforms,train,cal,halves=prepare()
    prior=[r for r in table('dual-gate') if r['arm']=='scaled_score']
    rows=[]
    for fold in range(2):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,'blend',key]
        def batch(d):
            return {name:(x,y,v) for name,x,y,v in match(model,d)}
        fitted=batch(train)
        calx=list(map(batch,cal))
        panels={k:batch(d) for k,d in halves[fold].items()}
        for arm,(x,y,_) in fitted.items():
            primary,secondary=head(x),head(y)
            def score(v):
                return combine(primary(v[arm][0]),secondary(v[arm][1]))[0]['scaled_score']
            blocks=list(map(score,calx))
            p=np.concatenate([s[m] for s,m,*_ in blocks])
            t=np.nextafter(np.sort(p)[-824],np.inf)
            h=np.nextafter(max(c[:,44:].max() for _,_,c,_,_ in blocks),np.inf)
            assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
            for (cat,angle),panel in panels.items():
                s,m,c,right,probe=score(panel)
                accept=(s.max(2)>=t)&(c>=h)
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
                    if arm=='global':
                        assert t==float(r['t']) and h==float(r['h'])
                        assert all(str(v)==r[k] for k,v in row.items())
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,scope=scope,
                                     t=t,h=h,panel_tv=panel[arm][2],**row))
    assert len(rows)==256
    save(ROOT/'band-path.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
