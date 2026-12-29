"""Run from CameraLab after gate_sweep."""
import gate_sweep as gs
from query_margin import (prepare,combine,normalize,np,ROOT,table,save,threadpool_limits,
                          head,FIELDS,project,batch,residuals)
from quarter_final import subset


def learn(x,start):
    r=start
    obj=abs(x@r).sum()
    for _ in range(30):
        y=np.where(x@r>=0,1.,-1.)
        u,_,vt=np.linalg.svd(x.T@y,full_matrices=False)
        r=u@vt
        after=abs(x@r).sum()
        assert after>=obj-1e-8
        obj=after
    return r


def read_batch(model,bank,res,d):
    vectors,export=[],[]
    baseline=batch(model,bank,res,d,[],export,vectors)['centroid']
    (blob,_),=export
    assert len(vectors)==6
    for (a,x),(b,y) in zip(vectors,vectors[2:4]):
        assert a==b and np.array_equal(x,y)
    return baseline,blob,dict(vectors[:2]),dict(vectors[4:])


def rotations(first,other):
    choices={a:{} for a in ['full','qr','itq','shared','float']}
    for k,_,width in FIELDS:
        x=np.vstack([v[2][k] for v in (first,other)])
        q=np.vstack([v[3][k] for v in (first,other)])
        assert x.shape==(480,width) and q.shape==(960,width)
        target=x+q.reshape(480,2,width).mean(1)
        minimum=np.linalg.norm(target,axis=1).min()
        assert minimum>1e-6
        print(k,'min shared target',minimum,flush=True)
        r,a=np.linalg.qr(np.random.default_rng(2026).normal(size=(width,width)))
        r=r*np.sign(a.diagonal())
        choices['full'][k]=choices['float'][k]=np.eye(width)
        choices['qr'][k]=r
        choices['itq'][k]=learn(x,r)
        choices['shared'][k]=learn(target,r)
    return choices


def encode(data,arm,rot,logs=None):
    baseline,blob,enroll,query=data
    rec=np.frombuffer(blob,'u1').reshape(-1,64).copy()
    n=len(rec)
    if arm=='float':
        packed=np.hstack([np.ascontiguousarray(enroll[k],dtype='<f4').view('u1')
                          for k,_,_ in FIELDS]+[rec[:,24:32],rec[:,48:]]).tobytes()
        assert len(packed)==n*1304
        codes=np.frombuffer(packed,'u1').reshape(n,1304)
    else:
        for k,start,width in FIELDS:
            rec[:,start:start+width//8]=np.packbits(enroll[k]@rot[k]>=0,axis=1)
        packed=rec.tobytes()
        assert len(packed)==n*64
        codes=np.frombuffer(packed,'u1').reshape(n,64)
    appearance=np.hstack([rec[:,24:32],rec[:,48:]])
    assert np.array_equal(appearance,np.hstack([np.frombuffer(blob,'u1').reshape(n,64)[:,s]
                                                for s in [slice(24,32),slice(48,None)]]))
    if arm=='float':
        assert np.array_equal(appearance,codes[:,1280:])
    pair=tuple(x.copy() for x in baseline)
    for i,(k,start,width) in enumerate(FIELDS):
        x,q,r=enroll[k],query[k],rot[k]
        assert np.allclose(r.T@r,np.eye(width),atol=1e-10)
        ideal=q@x.T
        assert np.allclose((q@r)@(x@r).T,ideal,atol=1e-10)
        if arm=='float':
            offset=i*192*4
            u=codes[:,offset:offset+width*4].view('<f4').astype(float)
            z=q@u.T
            assert np.allclose(z,ideal,atol=1e-7)
        else:
            bits=np.unpackbits(codes[:,start:start+width//8],axis=1).astype(float)*2-1
            z=(q@r)@bits.T/np.sqrt(width)
            u=bits/np.sqrt(width)
        if arm=='full':
            assert packed==blob and np.allclose(z,baseline[0][:,:,i],atol=1e-12)
        else:
            for features in pair:
                features[:,:,i]=z
        if logs is not None:
            mate=np.arange(2*n)[:,None]//2==np.arange(n)
            err=(z-ideal)**2
            logs.append(dict(key=k,n=n,nonmates=(~mate).sum(),genuine_sse=err[mate].sum(),
                nonmate_sse=err[~mate].sum(),quant_sse=((x@r-u)**2).sum(),
                imbalance='' if arm=='float' else abs(bits.mean(0)).mean()))
    return pair


def run():
    model,transforms,train,cal,halves=prepare()
    gs.rows,gs.audit=[],[]
    records=[]
    shifted=subset(train,(np.arange(240)[:,None]*4+[1,2,3,0]).ravel())
    for fold in range(2):
        bank={}
        for k,_,width in FIELDS:
            model[k+'_proj']=transforms[fold,'blend',k]
            raw=np.vstack([d[k] for (_,angle),d in halves[1-fold].items() if angle==0])
            bank[k]=normalize(project(model,k,raw)[:,:width]).astype(float)
        res=residuals(bank)
        def fetch(d):
            return read_batch(model,bank,res,d)
        fitted=fetch(train)
        maps=rotations(fitted,fetch(shifted))
        calibration=list(map(fetch,cal))
        panels={k:fetch(d) for k,d in halves[fold].items()}
        for arm,rot in maps.items():
            a,b=encode(fitted,arm,rot)
            primary,secondary=head(a),head(b)
            def score(d,info=None):
                logs=[]
                x,y=encode(d,arm,rot,logs)
                if info:
                    records.extend(dict(fold=fold,arm=arm,category=info[0],start=info[1],**r) for r in logs)
                return combine(primary(x),secondary(y))[0]['scaled_score']
            gs.observe(fold,arm,list(map(score,calibration)),{k:score(d,k) for k,d in panels.items()})
    old=[r for r in table('gate-sweep') if r['arm']=='centroid']
    new=[r for r in gs.rows if r['arm']=='full']
    assert len(old)==len(new)==64
    for a,b in zip(old,new):
        assert all(str(v)==a[k] for k,v in b.items() if k!='arm')
    assert len(gs.rows)==320 and len(gs.audit)==20
    save(ROOT/'sign-turn.csv',gs.rows)
    save(ROOT/'sign-turn-audit.csv',gs.audit)
    save(ROOT/'sign-turn-error.csv',records)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
