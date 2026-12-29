"""Run in CameraLab after band_grad. Reuse the established ABO split."""
from band_grad import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,rotate,ANGLES,fit,groups,pack,crop,cv2,Path,
    hashlib,ThreadPoolExecutor)
from record64 import compare,normalize



def signal(model,d):
    cos,means=[],[]
    for key in ['low','sig']:
        v=normalize(d[key][::2]-model[key+'_mean']).reshape(-1,2,768).astype(float)
        cos.append((v[:,0]*v[:,1]).sum(1))
        means.append(normalize(v.mean(1)))
    return np.column_stack(cos+means)


def learn(x,y,k):
    a=x[:,:k]
    center=a.mean(0)
    scale=np.ones(k)
    scale[:2]=a[:,:2].std(0)
    m=(a-center)/scale
    alpha=np.linalg.solve(m@m.T+np.eye(len(y)),y-y.mean())
    w=(m.T@alpha)/scale
    b=-center@w
    assert np.allclose(a@w+b,m@(m.T@alpha))
    return w,b


def truth(z):
    return z[np.arange(len(z)),np.arange(len(z))//2].reshape(-1,2).mean(1)


def run(observer=None):
    cv2.setNumThreads(1)
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    cal=[fetch(ix[40:80]) for ix in order]
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for key,width in [('low',256),('sig',128)]:
        model[key+'_mean']=train[key].mean(0)
        model[key+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')


    def features(d,base=False,predictor=None):
        original=np.frombuffer(pack(model,d,2),'u1').reshape(-1,64)
        q=subset(d,slice(1,None,2))
        if base:
            return compare(model,original.tobytes(),q)[1],None,0
        g=original.copy()
        g[:,31]=128
        clipped=0
        if predictor is not None:
            w,b=predictor
            units=np.rint((signal(model,d)[:,:len(w)]@w+b)/step)
            clipped=(abs(units)>127).sum()
            g[:,31]=(128+np.clip(units,-127,127)).astype('u1')
        blob=g.tobytes()
        assert len(blob)==64*len(g)
        buf=np.frombuffer(blob,'u1').reshape(-1,64)
        assert np.array_equal(buf[:,:31],original[:,:31]) and np.array_equal(buf[:,32:],original[:,32:])
        x=compare(model,blob,q)[1]
        bits=np.unpackbits(buf[:,:31],axis=1).astype(float)*2-1
        v=normalize(normalize(q['low']-model['low_mean'])@model['low_proj'][:,:248])
        x[:,:,0]=v.astype(float)@bits.T/np.sqrt(248)
        return x,buf[:,31].astype(float)-128,clipped

    rows,audit=[],[]
    allsets={('cal',str(i),0):d for i,d in enumerate(cal)}
    allsets.update(test)
    controls,reference={},{}
    for arm,k,factor in [('base',0,0),('pad',0,0),('cos_half',2,.5),('cos_full',2,1),
                         ('joint_half',1538,.5),('joint_full',1538,1)]:
        if not k:
            x=features(train,arm=='base')[0]
            scale=StandardScaler().fit(x.reshape(-1,15))
            def design(v):
                return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
            weights,_=fit(design(x),'smooth',None)
            y=truth(design(x)@weights)
            step=4*y.std()/127
            assert step>0
        pred=learn(signal(model,train),y,k) if k else None
        panels={}
        for key,d in allsets.items():
            group,cat,a=key
            mat,units,clip=features(d,arm=='base',pred)
            z=design(mat)@weights
            if arm=='pad':
                reference[key]=z
            if k:
                assert np.array_equal(z,reference[key])
                estimate=y.mean()+step*units
                true=truth(z)
                non=np.where(np.arange(len(z))[:,None]//2!=np.arange(z.shape[1]),z,-np.inf).max(0)
                if factor==1:
                    audit.append(dict(arm=arm,group=group,category=cat,start=a,n=len(true),clipped=clip,
                        mae=np.abs(estimate-true).mean(),constant=np.abs(y.mean()-true).mean(),
                        r2=1-((estimate-true)**2).sum()/((true-true.mean())**2).sum(),
                        genuine_corr=np.corrcoef(estimate,true)[0,1],wrong_corr=np.corrcoef(estimate,non)[0,1],
                        mean=estimate.mean(),observed=true.mean(),step=step))
                z=z-factor*step*units
            panels[key]=z
        blocks=[scores(panels['cal',str(i),0],0) for i in range(6)]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        if observer is not None:
            def score_reference(d):
                mat,units,_=features(d,arm=='base',pred)
                z=design(mat)@weights
                return z-factor*step*units if k else z
            observer(arm,panels,t,h,y.mean(),score_reference)
        for key in test:
            group,cat,a=key
            z=panels[key]
            s,_,c,right,probe=scores(z,0)
            top=s.argmax(2)
            accept=(s.max(2)>=t)&(c>=h)
            hit=accept[:,:44]&right
            err=accept[:,44:]
            if not k:
                controls[key]=top,hit,err
            before,good,bad=controls[key]
            for row in evaluate(z,t,h):
                if arm=='base':
                    ref,=[r for r in table('band-grad') if r['arm']==arm and r['category']==cat and
                          r['start']==str(a) and r['scope']==row['scope']]
                    assert all(str(v)==ref[f] for f,v in row.items())
                n=1 if row['scope']=='first' else len(s)
                target=(top[:n,44:]+np.arange(n)[:,None])%len(s)
                freq=np.bincount(target[err[:n]],minlength=len(s))
                rows.append(dict(arm=arm,group=group,category=cat,start=a,t=t,h=h,
                    flips=(top[:n]!=before[:n]).sum(),gained=(hit&~good)[:n].sum(),lost=(good&~hit)[:n].sum(),
                    added=(err&~bad)[:n].sum(),removed=(bad&~err)[:n].sum(),
                    offenders=(freq>0).sum(),peak=freq.max(),**row))
    assert len(rows)==264 and len(audit)==56
    save(ROOT/'expected-view.csv',rows)
    save(ROOT/'expected-audit.csv',audit)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
