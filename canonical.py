"""Run from CameraLab after kiss_metric and pose_fold."""
from kiss_metric import (split,coverage,table,read,subset,datasets,np,save,ROOT,metric,
    StandardScaler,scores,evaluate,threadpool_limits,rotate,ANGLES,fit,compare,normalize,pack,csv)


def paired(views,mu):
    rows=[]
    for v,num in views:
        u=normalize((v-mu).astype(float))
        a=np.repeat(normalize(u[::2].reshape(-1,2,768).mean(1)),2,0)
        x=np.hstack([a,u[1::2]])
        rows.append((x-x.mean(0))/np.sqrt(2*num))
    z=np.vstack(rows)
    assert z.shape==(2016,1536)
    return z.T@z/288


def maps(c,ridge,root):
    def whiten(m):
        eig,u=np.linalg.eigh(m)
        return (u/np.sqrt(eig+ridge*np.trace(m)/768))@u.T
    x=whiten(c[:768,:768])
    y=whiten(c[768:,768:])
    cross=x@c[:768,768:]@y
    u,s,vt=np.linalg.svd(cross)
    assert s.max()<1+1e-8 and np.allclose(u.T@cross@vt.T,np.diag(s))
    s[s<1e-10]=0
    def lift(w,v):
        m=((w@v)*np.sqrt(s))@u.T
        return m*(np.linalg.norm(root)/np.linalg.norm(m))
    return lift(x,u),lift(y,vt.T),s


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
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,ref,d,_ in datasets():
        if i>=6:
            refs.append(ref)
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    with (ROOT/'fixed-coverage.csv').open() as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==8 and all(r['single']==r['n'] for r in audit)
    assert len(refs)==4 and all(len(v['low'])==48 for v in refs)
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    rows,logs=[],[]
    transforms={}
    ob=subset(read('pose-fold'),slice(0,960))
    archive=table('kiss-metric')
    balances=[]
    for key,width in [('low',256),('sig',128)]:
        mu=train[key].mean(0)
        model[key+'_mean']=mu
        p=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
        base=list(np.split(train[key],6))+[r[key] for r in refs]
        lam,u,_=metric([normalize((v-mu).astype(float)) for v in base])
        root=(u*np.sqrt(lam))@u.T
        control=(root@p).astype('f')
        transforms['assisted_full',key]=(control,control)
        views=[(v,4) for angle in ANGLES for v in
               np.split(rotate(ob if angle%90 else train,angle)[key],6)]
        c=paired(views+[(r[key],1) for r in refs],mu)
        for ridge in [1,10]:
            a,b,s=maps(c,ridge,root)
            logs.append(dict(key=key,ridge=ridge,rank=(s>0).sum(),peak=s.max(),
                             effective=s.sum()**2/(s@s)))
            for blend in [False,True]:
                arm=('blend' if blend else 'cca')+str(ridge)
                transforms[arm,key]=tuple((((m+root)/2 if blend else m)@p).astype('f') for m in (a,b))
    suffix={}
    def matrix(d):
        blob=pack(model,d,2)
        assert len(blob)==16*len(d['lab'])
        records=np.frombuffer(blob,'u1').reshape(-1,64)
        assert np.array_equal(suffix.setdefault(id(d),records[:,48:].copy()),records[:,48:])
        if d is train:
            for k,v in [('low',records[:,:32]),('sig',records[:,32:48])]:
                balance=np.unpackbits(v,axis=1).mean(0)
                balances.append(dict(arm=arm,key=k,mean=balance.mean(),
                    deviation=abs(balance-.5).mean(),constant=((balance==0)|(balance==1)).sum()))
        return compare(query,blob,subset(d,slice(1,None,2)))[1]
    for arm in dict.fromkeys(k[0] for k in transforms):
        query=model.copy()
        for key in ['low','sig']:
            model[key+'_proj'],query[key+'_proj']=transforms[arm,key]
        x=matrix(train)
        calibration=list(map(matrix,cal))
        panels={key:matrix(v) for key,v in test.items()}
        scale=StandardScaler().fit(x.reshape(-1,15))
        def design(v):
            return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'smooth',None)
        blocks=[scores(design(v)@w,0) for v in calibration]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        for (group,cat,angle),v in panels.items():
            mat=design(v)
            z=mat@w
            for row in evaluate(z,t,h):
                if arm=='assisted_full':
                    prior,=[r for r in archive if r['arm']==arm and r['category']==cat and
                            r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                    assert t==float(prior['t']) and h==float(prior['h'])
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
    assert len(rows)==220 and len(balances)==10
    save(ROOT/'canonical.csv',rows)
    save(ROOT/'canonical-spectrum.csv',logs)
    save(ROOT/'canonical-balance.csv',balances)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
