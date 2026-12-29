"""Run in CameraLab after pose_fold."""
from pose_fold import (split,coverage,table,read,subset,datasets,np,save,ROOT,
                       StandardScaler,scores,evaluate,threadpool_limits,encoder,rotate,ANGLES)
from lookalikes import fit

from record64 import compare,normalize
from turn import pack
import csv


def moments(v):
    n=len(v)//4
    a=normalize(v[::2].reshape(n,2,-1).mean(1))
    q=v[1::2]
    idx=np.arange(2*n)//2
    d=q-a[idx]
    pos=d.T@d
    cross=np.outer(q.sum(0),a.sum(0))
    total=n*(q.T@q)+2*n*(a.T@a)-cross-cross.T
    neg=(total-pos)/(n-1)
    if n==12:
        wrong=(q[:,None]-a[None])[idx[:,None]!=np.arange(n)]
        assert np.allclose(neg,wrong.T@wrong/(n-1))
    return np.stack([pos,neg])/(2*n)


def metric(views):
    eye=np.eye(768)
    a,b=np.average([moments(v) for v in views],axis=0,weights=list(map(len,views)))
    ridge=np.trace(a+b)/1536
    m=np.linalg.inv(a+ridge*eye)-np.linalg.inv(b+ridge*eye)
    eig,u=np.linalg.eigh((m+m.T)/2)
    positive=np.maximum(eig,0)
    lam=positive/positive.mean()
    assert np.isfinite(lam).all() and np.isclose(lam.sum(),768)
    return lam,u,ridge


def run(observer=None):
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
    for key,width in [('low',256),('sig',128)]:
        mu=train[key].mean(0)
        model[key+'_mean']=mu
        p=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
        transforms['base',key]=p
        for source,extra in [('original',[]),('assisted',refs)]:
            views=list(np.split(train[key],6))+[r[key] for r in extra]
            lam,u,ridge=metric([normalize((v-mu).astype(float)) for v in views])
            for alpha in [1,.5]:
                arm=source+('_blend' if alpha<1 else '_full')
                values=(1-alpha)+alpha*lam
                root=(u*np.sqrt(values))@u.T
                assert np.allclose(root@root,(u*values)@u.T)
                transforms[arm,key]=(root@p).astype('f')
                logs.append(dict(arm=arm,key=key,ridge=ridge,retained=(lam>1e-8).sum(),
                     peak=values.max(),effective=values.sum()**2/(values@values),
                     leading32=values[-32:].sum()/768))
    suffix={}
    def matrix(d):
        blob=pack(model,d,2)
        assert len(blob)==16*len(d['lab'])
        lab=np.frombuffer(blob,'u1').reshape(-1,64)[:,48:].copy()
        assert np.array_equal(suffix.setdefault(id(d),lab),lab)
        return compare(model,blob,subset(d,slice(1,None,2)))[1]
    for arm in dict.fromkeys(k[0] for k in transforms):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[arm,key]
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
            if observer is not None:
                observer(arm,group,cat,angle,z,t,h)
            for row in evaluate(z,t,h):
                if arm=='base':
                    prior,=[r for r in table('pose-fold') if r['fit']==r['cal']=='1' and
                            r['category']==cat and r['start']==str(angle) and r['scope']==row['scope']]
                    assert all(str(val)==prior[k] for k,val in row.items())
                    assert t==.08585870779414241 and h==6.663939191081735
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
    assert len(rows)==220
    save(ROOT/'kiss-metric.csv',rows)
    save(ROOT/'kiss-spectrum.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
