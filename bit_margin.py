"""From CameraLab after dual_gate."""
from dual_gate import prepare,combine,match,normalize,np,ROOT,table,save,threadpool_limits
from selective import head
from scipy.special import softmax

FIELDS=[('low',0,192),('sig',32,128)]


def project(model,k,x):
    return normalize(normalize(x-model[k+'_mean'])@model[k+'_proj'])


def encoder(model,bank,lam,logs,directions=None):
    def update(d,stored):
        buf=np.frombuffer(stored,'u1').reshape(-1,64).copy()
        for k,start,width in FIELDS:
            col=slice(start,start+width//8)
            mean=model[k+'_mean']
            x=normalize(d[k][::2]-mean).reshape(-1,2,len(mean)).mean(1)+mean
            z=normalize(project(model,k,x)[:,:width]).astype(float)
            bits=np.unpackbits(buf[:,col],axis=1).astype(float)*2-1
            assert np.array_equal(bits>0,z>=0)
            ref=bank[k]
            w=softmax((bits@ref.T)/(np.sqrt(width)*.05),axis=1)
            delta=z-lam*(w@ref)
            if directions is not None:
                directions.append((k,normalize(delta)))
            new=delta>=0
            buf[:,col]=np.packbits(new,axis=1)
            logs.append(dict(key=k,n=len(z),refs=len(ref),bytes=ref.nbytes,
                flipped=(new!=(bits>0)).sum(),effective=(1/(w*w).sum(1)).sum(),
                minimum=np.linalg.norm(delta,axis=1).min()))
        if not lam:
            assert buf.tobytes()==stored
        return buf.tobytes()
    return update


def run():
    model,transforms,train,cal,halves=prepare()
    prior=[r for r in table('dual-gate') if r['arm']=='scaled_score']
    rows,summary=[],[]
    for fold in range(2):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,'blend',key]
        bank={}
        for k,_,width in FIELDS:
            raw=np.vstack([d[k] for (_,angle),d in halves[1-fold].items() if angle==0])
            bank[k]=normalize(project(model,k,raw)[:,:width]).astype(float)
            assert len(raw)==[768,780][fold]
        for lam in [0,.25,.5,1.]:
            arm='global' if not lam else str(lam)
            logs=[]
            update=encoder(model,bank,lam,logs)
            def batch(d):
                r=match(model,d,None,{},update)
                return r['replace'],r['scaled']
            x,y=batch(train)
            calx=list(map(batch,cal))
            logs.clear()
            panels={k:batch(d) for k,d in halves[fold].items()}
            assert logs[::4]==logs[2::4] and logs[1::4]==logs[3::4]
            for k,_,width in FIELDS:
                a=[v for i,v in enumerate(logs) if i%4<2 and v['key']==k]
                n=sum(v['n'] for v in a)
                assert n==[780,768][fold]
                summary.append(dict(fold=fold,arm=arm,key=k,n=n,refs=a[0]['refs'],bank_bytes=a[0]['bytes'],
                    change=sum(v['flipped'] for v in a)/(n*width),
                    effective=sum(v['effective'] for v in a)/n,minimum=min(v['minimum'] for v in a)))
            primary,secondary=head(x),head(y)
            def score(v):
                return combine(primary(v[0]),secondary(v[1]))[0]['scaled_score']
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
                                     t=t,h=h,**row))
    assert len(rows)==256
    save(ROOT/'bit-margin.csv',rows)
    save(ROOT/'bit-margin-bank.csv',summary)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
