"""From CameraLab after supplement."""
from supplement import (combine,data,hashlib,split,coverage,table,read,subset,datasets,np,save,
    ROOT,moments,StandardScaler,threadpool_limits,rotate,ANGLES,fit,normalize,csv,metric)


def head(v):
    scale=StandardScaler().fit(v.reshape(-1,v.shape[-1]))
    def design(v):
        return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
    w,_=fit(design(v),'smooth',None)
    return lambda a:design(a)@w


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
    rows,logs=[],[]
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
    prior=[r for r in table('supplement') if r['arm'] in ['pad','multi']]
    for fold in range(2):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,'blend',key]
        x,y=data(model,train,'multi')
        primary=head(x)
        pad=head(y[:,:,:15].copy())
        multi=head(y)
        def score(v):
            a,b=data(model,v,'multi')
            z=primary(a)
            s,m,c,r,p=combine(z,pad(b[:,:,:15].copy()))[0]['scaled_score']
            u,k,h,w,q=combine(z,multi(b))[0]['scaled_score']
            for left,right in [(s,u),(m,k),(r,w),(p,q),(np.isfinite(c),np.isfinite(h))]:
                assert np.array_equal(left,right)
            return s,m,c,r,p,h
        blocks=list(map(score,cal))
        neg=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(neg)[-824],np.inf)
        assert len(neg)==411840 and (neg>=t).sum()<=823
        h0,h1=[np.nextafter(max(b[k][:,44:].max() for b in blocks),np.inf) for k in [2,5]]
        for (cat,angle),v in halves[fold].items():
            s,m,c,right,probe,alt=score(v)
            valid=(s.max(2)>=t)&np.isfinite(c)
            initial=valid&(c>=h0)
            secondary=valid&(alt>=h1)
            dist=abs(c-h0)
            near=valid&(dist<=1.5)
            rules=dict(pad=np.zeros_like(valid),multi=valid,both=initial,
                       narrow=valid&(dist<=.5),middle=near,wide=valid&(dist<=3),
                       veto=near&initial,rescue=near&~initial)
            for arm,route in rules.items():
                accept=np.where(route,secondary,initial)
                assert not ((accept|route)&~valid).any()
                if arm in ['both','veto']:
                    assert not (accept&~initial).any()
                if arm=='rescue':
                    assert not (initial&~accept).any()
                if arm=='both':
                    assert np.array_equal(accept,initial&secondary)
                for scope,n in [('first',1),('all',len(s))]:
                    hits=accept[:n,:44]&right[:n]
                    err=accept[:n,44:]
                    before=initial[:n,:44]&right[:n]
                    old=initial[:n,44:]
                    row=dict(eligible=((s[:n,:44].max(2)>=t)&right[:n]).sum(),n=len(s),
                        correct=hits.sum(),known=hits.size,plus=hits[:,::2].sum(),minus=hits[:,1::2].sum(),
                        rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),unknown=err.sum(),
                        absent=err.size,ever=len(set(probe[:n,44:][err])),false_pairs=(s[:n][m[:n]]>=t).sum(),
                        pairs=m[:n].sum())
                    if arm in ['pad','multi']:
                        ref,=[r for r in prior if r['fold']==str(fold) and r['category']==cat and
                            r['start']==str(angle) and r['scope']==scope and r['arm']==arm]
                        assert all(str(val)==ref[k] for k,val in row.items())
                        assert t==float(ref['t']) and (h0 if arm=='pad' else h1)==float(ref['h'])
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,scope=scope,
                        t=t,h0=h0,h1=h1,passed=valid[:n].sum(),routed=route[:n].sum(),
                        gained=(hits&~before).sum(),lost=(before&~hits).sum(),
                        new_false=(err&~old).sum(),prevented=(old&~err).sum(),**row))
    assert len(rows)==512
    save(ROOT/'selective.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
