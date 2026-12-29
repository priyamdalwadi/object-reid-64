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
            lam,u,ridge=metric(*((source+target)/2))
            root=(u*np.sqrt(lam))@u.T
            idx=np.arange(767,767-width,-1)
            trunc=u[:,idx]*np.sqrt(lam[idx])
            trunc*=np.sign(trunc[abs(trunc).argmax(0),np.arange(width)])
            q,r=np.linalg.qr(np.random.default_rng(2026).normal(size=(width,width)))
            q*=np.sign(np.diag(r))
            assert np.allclose(q.T@q,np.eye(width)) and min(lam[idx])>0
            transforms[fold,key]={k:v.astype('f') for k,v in
                dict(gauss=root@p,rot=trunc@q,root=root,trunc=trunc).items()}
            logs.append(dict(fold=fold,key=key,mass=lam[idx].sum()/lam.sum(),
                effective=lam.sum()**2/(lam@lam),retained=lam[idx].sum()**2/(lam[idx]@lam[idx])))
    prior=[r for r in table('domain-metric') if r['arm']=='blend']
    errors=[]
    sizes=dict(gauss=64,rot=64,gauss_float=1552,rot_float=1552,root_float=6160)
    keys=['low','sig']
    for fold in range(2):
        def matrix(d,arm,info=None):
            basis=arm.split('_')[0]
            floating=arm.endswith('_float')
            fields=[]
            probes=[]
            refs=[]
            checks=[]
            for key in keys:
                maps=transforms[fold,key]
                model[key+'_proj']=maps['gauss']
                mu=model[key+'_mean']
                g=normalize(normalize(d[key][::2]-mu).reshape(-1,2,768).mean(1)+mu-mu)
                q=normalize(d[key][1::2]-mu)
                def apply(name):
                    v=normalize(g@maps[name])
                    y=normalize(q@maps[name])
                    assert np.allclose((v*v).sum(1),1) and np.allclose((y*y).sum(1),1)
                    return v,y.astype(float)
                def cosine(name):
                    v,y=apply(name)
                    return y@v.astype(float).T
                if info:
                    refs.append(cosine('root'))
                if arm=='rot_float':
                    checks.append(cosine('trunc'))
                v,y=apply(basis)
                probes.append(y)
                fields.append(np.ascontiguousarray(v,dtype='<f4').view('u1') if floating
                              else np.packbits(v>=0,axis=1))
            original=pack(model,d,2)
            ref=np.frombuffer(original,'u1').reshape(-1,64)
            blob=np.hstack(fields+[ref[:,48:]]).tobytes()
            assert len(blob)==len(ref)*sizes[arm]
            if arm=='gauss':
                assert original==blob
            stored=np.frombuffer(blob,'u1').reshape(-1,sizes[arm])
            dummy=np.zeros_like(ref)
            dummy[:,48:]=stored[:,-16:]
            x=compare(model,dummy.tobytes(),subset(d,slice(1,None,2)))[1]
            cursor=0
            for j,y in enumerate(probes):
                width=y.shape[1]
                end=cursor+(4*width if floating else width//8)
                raw=stored[:,cursor:end]
                cursor=end
                if floating:
                    dot=y@raw.copy().view('<f4').astype(float).T
                else:
                    b=2*np.unpackbits(raw,axis=1).astype(float)-1
                    dot=y@b.T/np.sqrt(width)
                if checks:
                    assert np.allclose(dot,checks[j],atol=2e-6)
                x[:,:,j]=dot
                if info:
                    same=np.arange(len(y))[:,None]//2==np.arange(len(ref))
                    for label,mask in [('mate',same),('nonmate',~same)]:
                        delta=(dot-refs[j])[mask]
                        corrected=(dot*(1 if floating else np.sqrt(np.pi/2))-refs[j])[mask]
                        errors.append(dict(fold=fold,arm=arm,category=info[0],start=info[1],
                            key=keys[j],pairs=label,n=mask.sum(),sse=delta@delta,
                            scaled_sse=corrected@corrected,rmse=np.sqrt(np.mean(delta**2)),
                            scaled_rmse=np.sqrt(np.mean(corrected**2))))
            assert cursor==sizes[arm]-16
            return x
        for arm,size in sizes.items():
            x=matrix(train,arm)
            calibration=[matrix(v,arm) for v in cal]
            scale=StandardScaler().fit(x.reshape(-1,15))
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
                z=design(matrix(d,arm,(cat,angle)))@w
                audit.append(scores(z,0))
                s,_,_,right,_=audit[-1]
                eligible=right&(s[:,:44].max(2)>=t)
                for row in evaluate(z,t,h):
                    if arm=='gauss':
                        r,=[r for r in prior if r['fold']==str(fold) and r['category']==cat
                            and r['start']==str(angle) and r['scope']==row['scope']]
                        assert all(str(v)==r[k] for k,v in row.items())
                        assert t==float(r['t']) and h==float(r['h'])
                    n=1 if row['scope']=='first' else len(s)
                    rows.append(dict(fold=fold,arm=arm,bytes=size,category=cat,start=angle,t=t,h=h,
                                     eligible=eligible[:n].sum(),**row))
            budget.append(diagnostic(arm,fold,audit))
    assert len(rows)==320 and len(errors)==640
    save(ROOT/'spectral.csv',rows)
    save(ROOT/'spectral-errors.csv',errors)
    save(ROOT/'spectral-spectrum.csv',logs)
    save(ROOT/'spectral-budget.csv',budget)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
