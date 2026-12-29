"""From CameraLab after sign_turn."""
from sign_turn import (gs,prepare,combine,np,normalize,ROOT,table,save,threadpool_limits,
                       head,FIELDS,project,residuals,read_batch,encode)


def scaling(model,train,bank,fold,stats):
    out={'full':{}}
    for k,_,width in FIELDS:
        out['full'][k]=np.eye(width)
        a=bank[k]
        b=normalize(project(model,k,train[k])[:,:width]).astype(float)
        assert len(a)==[768,780][fold] and len(b)==960
        def moment(v):
            return v.T@v/len(v)
        for name,m in [('bank',moment(a)),('blend',(moment(a)+moment(b))*.5)]:
            val,u=np.linalg.eigh(m)
            assert np.isclose(val.sum(),1) and val.min()>-1e-9
            ridge=val.mean()
            stats.append(dict(fold=fold,key=k,source=name,lo=val.min(),hi=val.max(),
                effective=val.sum()**2/(val@val),condition=(val.max()+ridge)/(val.min()+ridge)))
            for label,power in [('25',-.25),('50',-.5)]:
                w=(u*(val+ridge)**power)@u.T
                assert np.allclose(w,w.T)
                out.setdefault(name+label,{})[k]=w
    return out


def transform(data,weights,info=None):
    baseline,blob,x,q=data
    gallery,probes={},{}
    identity={}
    for k,_,width in FIELDS:
        w=weights[k]
        identity[k]=np.eye(width)
        a,b=x[k]@w,q[k]@w
        minimum=min(np.linalg.norm(v,axis=1).min() for v in [a,b])
        assert minimum>1e-6
        gallery[k],probes[k]=normalize(a),normalize(b)
        if info is not None:
            bits=np.where(a>=0,1.,-1.)
            ok=bits.std(0)>0
            centered=bits[:,ok]-bits[:,ok].mean(0)
            corr=normalize(centered.T)@normalize(centered.T).T
            values=abs(corr[np.triu_indices(len(corr),1)])
            assert len(values)>0
            info.append(dict(key=k,minimum=minimum,bias=abs(bits.mean(0)).mean(),
                             correlation=values.mean(),constant=(~ok).sum()))
    return (baseline,blob,gallery,probes),identity


def run():
    model,transforms,train,cal,halves=prepare()
    gs.rows,gs.audit=[],[]
    records=[]
    stats=[]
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
        maps=scaling(model,train,bank,fold,stats)
        calibration=list(map(fetch,cal))
        panels={k:fetch(d) for k,d in halves[fold].items()}
        for arm,rot in maps.items():
            v,identity=transform(fitted,rot)
            a,b=encode(v,arm,identity)
            primary,secondary=head(a),head(b)
            def score(d,info=None):
                logs=[]
                v,identity=transform(d,rot,logs)
                x,y=encode(v,arm,identity)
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
    save(ROOT/'bank-whiten.csv',gs.rows)
    save(ROOT/'bank-whiten-audit.csv',gs.audit)
    save(ROOT/'bank-whiten-bits.csv',records)
    save(ROOT/'bank-whiten-spectrum.csv',stats)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
