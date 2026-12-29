"""From CameraLab after bit_margin."""
from bit_margin import (prepare,combine,match,normalize,np,ROOT,table,save,threadpool_limits,
                        head,softmax,FIELDS,project,encoder)


def residuals(bank):
    out={}
    for k,a in bank.items():
        x=a.reshape(-1,4,a.shape[-1])
        adjacent=np.roll(x,1,axis=1)+np.roll(x,-1,axis=1)
        assert np.linalg.norm(adjacent,axis=2).min()>1e-6
        target=normalize(adjacent).reshape(a.shape)
        assert np.array_equal(target[::4],target[2::4])
        assert np.array_equal(target[1::4],target[3::4])
        out[k]=a-target
    return out


def batch(model,bank,res,d,logs,export=None,directions=None):
    update=encoder(model,bank,.5,[],directions)
    blobs=[]
    def capture(data,stored):
        blobs.append(update(data,stored))
        return blobs[-1]
    r=match(model,d,None,{},capture)
    assert len(blobs)==2 and blobs[0]==blobs[1]
    buf=np.frombuffer(blobs[0],'u1').reshape(-1,64)
    base=r['replace'],r['scaled']
    out=dict(control=base)
    for arm in ('centroid','half','full'):
        out[arm]=tuple(v.copy() for v in base)
    for i,(k,start,width) in enumerate(FIELDS):
        bits=2*np.unpackbits(buf[:,start:start+width//8],axis=1).astype(float)-1
        q=normalize(normalize(d[k][1::2]-model[k+'_mean'])@model[k+'_proj'][:,:width]).astype(float)
        assert np.allclose(q@bits.T/np.sqrt(width),base[0][:,:,i],atol=1e-6)
        w=softmax((q@bank[k].T)/.05,axis=1)
        offset=w@res[k]
        for arm,change in [('centroid',.5*(w@bank[k])),('half',.5*offset),('full',offset)]:
            v=q-change
            minimum=np.linalg.norm(v,axis=1).min()
            assert minimum>1.e-6
            if export is not None and i==0 and arm=='centroid':
                export.append((blobs[0],v))
            if directions is not None and arm=='centroid':
                directions.append((k,normalize(v)))
            sim=normalize(v)@bits.T/np.sqrt(width)
            for x in out[arm]:
                x[:,:,i]=sim
            logs.append(dict(key=k,arm=arm,n=len(q),minimum=minimum,
                             effective=(1/(w*w).sum(1)).sum()))
    for pair in out.values():
        for a,b in zip(pair,base):
            assert np.array_equal(a[:,:,2:],b[:,:,2:])
    return out


def run(observer=None):
    model,transforms,train,cal,halves=prepare()
    prior=[r for r in table('bit-margin') if r['arm']=='0.5']
    rows,summary=[],[]
    for fold in range(2):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,'blend',key]
        bank={}
        for k,_,width in FIELDS:
            raw=np.vstack([d[k] for (_,angle),d in halves[1-fold].items() if angle==0])
            bank[k]=normalize(project(model,k,raw)[:,:width]).astype(float)
            assert len(raw)==[768,780][fold]
        res=residuals(bank)
        fitted=batch(model,bank,res,train,[])
        calibration=[batch(model,bank,res,d,[]) for d in cal]
        logs=[]
        data={k:batch(model,bank,res,d,logs) for k,d in halves[fold].items()}
        for arm,(x,y) in fitted.items():
            calx=[v[arm] for v in calibration]
            panels={k:v[arm] for k,v in data.items()}
            if arm!='control':
                for k in bank:
                    a=[r for r in logs if r['key']==k and r['arm']==arm]
                    n=sum(r['n'] for r in a)
                    assert n==[1560,1536][fold]
                    summary.append(dict(fold=fold,key=k,arm=arm,n=n,
                        minimum=min(v['minimum'] for v in a),effective=sum(v['effective'] for v in a)/n))
            primary,secondary=head(x),head(y)
            def score(v):
                return combine(primary(v[0]),secondary(v[1]))[0]['scaled_score']
            blocks=list(map(score,calx))
            p=np.concatenate([s[m] for s,m,*_ in blocks])
            t=np.nextafter(np.sort(p)[-824],np.inf)
            h=np.nextafter(max(c[:,44:].max() for _,_,c,_,_ in blocks),np.inf)
            assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
            if observer is not None:
                observer(fold,arm,blocks,{k:score(v) for k,v in panels.items()})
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
                    if arm=='control':
                        assert t==float(r['t']) and h==float(r['h'])
                        assert all(str(v)==r[k] for k,v in row.items())
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,scope=scope,
                                     t=t,h=h,**row))
    assert len(rows)==256
    save(ROOT/'query-margin.csv',rows)
    save(ROOT/'query-margin-bank.csv',summary)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
