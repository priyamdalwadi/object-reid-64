"""Known-panel correction from 12 reference objects per group."""
from pose_fold import (split,coverage,table,read,subset,datasets,np,save,ROOT,
                       StandardScaler,scores,evaluate,threadpool_limits,encoder,rotate,ANGLES)
from look_data import pack,compare
from record64 import normalize
from richer_training import prepare,minimize,logsumexp,softmax,expit,csv

KEYS=['low','sig']


def fit(parts):
    def loss(w):
        value=.5*w[:-1]@w[:-1]/480
        grad=w.copy()/480
        grad[-1]=0
        for (pos,neg),mass in zip(parts,[1/6]*6):
            good=pos@w
            logits=neg@w
            z=logsumexp(logits,axis=1)-np.log(neg.shape[1])
            a=mass/(2*len(pos))
            value+=a*(np.logaddexp(0,-good).sum()+np.logaddexp(0,z).sum())
            g=softmax(logits,axis=1)*expit(z)[:,None]
            grad+=a*(neg.reshape(-1,len(w)).T@g.ravel()-pos.T@expit(-good))
        return value,grad
    center=np.linspace(-.1,.1,16)
    fd=np.array([(loss(center+d)[0]-loss(center-d)[0])/2e-6 for d in np.eye(16)*1e-6])
    diff=abs(fd-loss(center)[1]).max()
    res=minimize(loss,np.zeros(16),jac=True,method='L-BFGS-B',options=dict(ftol=1e-14,gtol=1e-9))
    grad=abs(res.jac).max()
    assert diff<1e-6 and res.success and grad<1e-5
    return res.x,dict(gradient=grad,diff=diff,iterations=res.nit)


def run():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    base=encoder(train)
    scale=StandardScaler().fit(base(train).reshape(-1,15))
    ref,=[r for r in table('lookalikes-fit') if r['arm']=='smooth']
    w=np.array([float(ref['w'+str(i)]) for i in range(16)])
    model=dict(mean=scale.mean_,scale=scale.scale_,weights=w[:-1],offset=w[-1])
    for k,width in zip(KEYS,[256,128]):
        model[k+'_mean']=train[k].mean(0)
        model[k+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
    selected=set()
    refs=[]
    for i in range(6):
        take=[]
        for j,k in enumerate(fam[i,:40]):
            if k not in selected:
                selected.add(k)
                take.append(order[i,j])
            if len(take)==12:
                break
        assert len(take)==12
        refs.append(fetch(np.array(take)))
    assert len(selected)==72 and not selected.intersection(fam[:,40:].ravel())
    kept=[order[i,:40][~np.isin(fam[i,:40],list(selected))] for i in range(6)]
    assert min(map(len,kept))>=2
    print('training sizes',list(map(len,kept)),flush=True)
    with (ROOT/'fixed-coverage.csv').open() as f:
        assert all(r['n']==r['single'] for r in csv.DictReader(f))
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
    rows=[]
    names=list(dict.fromkeys(key[1] for key in test))
    assert len(names)==len(refs)==10
    def report(arm,predict):
        blocks=[scores(predict(i,d),0) for i,d in enumerate(cal)]
        p=np.concatenate([s[mask] for s,mask,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        for (group,cat,angle),d in test.items():
            z=predict(names.index(cat),d)
            for row in evaluate(z,t,h):
                if arm=='base':
                    prior,=[r for r in table('pose-fold') if r['fit']==r['cal']=='1' and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(v)==prior[k] for k,v in row.items())
                    assert t==.08585870779414241 and h==6.663939191081735
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
    def design(x):
        return np.dstack([(x-scale.mean_)/scale.scale_,np.ones(x.shape[:2])])
    report('base',lambda i,d:design(base(d))@w)
    reduced=fetch(np.concatenate(kept))
    baseline=encoder(reduced)
    scale=StandardScaler().fit(baseline(reduced).reshape(-1,15))
    mu={k:reduced[k].mean(0) for k in KEYS}
    logs=[]
    means=[]
    for i,d in enumerate(refs):
        delta={k:d[k].mean(0)-mu[k] for k in KEYS}
        means.append(delta)
        logs.append(dict(category=names[i],fit=len(kept[i]) if i<6 else 0,
                         refs=len(d['lab'])//4,**{k:np.linalg.norm(v) for k,v in delta.items()}))
    for arm,strength in [('reduced',0),('center',None),('partial',.5),('remove',1)]:
        def inputs(i,d):
            m=model.copy()
            a=d.copy()
            for k in KEYS:
                delta=means[i][k]
                m[k+'_mean']=refs[i][k].mean(0) if strength is None else mu[k]
                if strength and np.linalg.norm(delta)>=1e-8:
                    u=normalize(delta)
                    x=d[k]-mu[k]
                    a[k]=d[k]-strength*(x@u)[:,None]*u
                assert np.linalg.norm(a[k]-m[k+'_mean'],axis=1).min()>1e-8
            blob=pack(m,a,2)
            assert len(blob)==64*(len(a['lab'])//4)
            original=pack(model,d,2)
            assert np.array_equal(np.frombuffer(blob,'u1').reshape(-1,64)[:,48:],
                                  np.frombuffer(original,'u1').reshape(-1,64)[:,48:])
            x=compare(m,blob,subset(a,slice(1,None,2)))[1]
            if arm=='reduced':
                assert np.array_equal(x,baseline(d))
            assert (x[:,:,14]>0).all() and np.isfinite(x).all()
            return design(x)
        parts=[prepare(inputs(i,fetch(ix)),len(ix)) for i,ix in enumerate(kept)]
        weights,diag=fit(parts)
        print(arm,diag,flush=True)
        report(arm,lambda i,d:inputs(i,d)@weights)
    assert len(rows)==220
    save(ROOT/'common-axis.csv',rows)
    save(ROOT/'common-axis-groups.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
