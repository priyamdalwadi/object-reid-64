"""Run after kiss_metric from CameraLab."""
from kiss_metric import (split,coverage,table,read,subset,datasets,np,save,ROOT,metric,
    StandardScaler,scores,evaluate,threadpool_limits,rotate,ANGLES,fit,compare,normalize,pack,csv)


def decode(a):
    assert a.dtype==np.uint8 and a.max()<243
    return ((a[:,:,None]//(3**np.arange(5)))%3-1).reshape(len(a),-1)


def encode(v):
    b=((v.reshape(len(v),-1,5)+1)@(3**np.arange(5))).astype('u1')
    assert np.array_equal(decode(b),v)
    return b


def run():
    allcodes=np.arange(243,dtype='u1')[:,None]
    assert np.array_equal(encode(decode(allcodes)),allcodes)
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
    fields=[('low',0,32),('sig',32,48)]
    for key,left,right in fields:
        mu=train[key].mean(0)
        model[key+'_mean']=mu
        p=np.random.default_rng(2026).normal(size=(768,(right-left)*8)).astype('f')
        views=list(np.split(train[key],6))+[r[key] for r in refs]
        lam,u,_=metric([normalize((v-mu).astype(float)) for v in views])
        model[key+'_proj']=(((u*np.sqrt(lam))@u.T)@p).astype('f')

    def matrix(d,arm,label):
        q=subset(d,slice(1,None,2))
        original=np.frombuffer(pack(model,d,2),'u1').reshape(-1,64)
        rec=original.copy()
        if arm=='full':
            return compare(model,rec.tobytes(),q)[1]
        expected=[]
        for key,left,right in fields:
            width=(right-left)*5
            prefix=model[key+'_proj'][:,:width]
            if arm=='pad':
                rec[:,left+width//8:right]=0
                continue
            x=normalize(d[key][::2]-model[key+'_mean'])@prefix
            a,b=x[::2],x[1::2]
            keep=(a>=0)==(b>=0)
            n=keep.sum(1)
            mean=(a+b)*.5
            if arm.startswith('strong'):
                ix=np.argsort(-abs(mean),axis=1,kind='stable')
                keep=np.argsort(ix,axis=1)<n[:,None]
            v=np.where(keep,np.where(mean>=0,1,-1),0)
            rec[:,left:right]=encode(v)
            expected.append(n)
        blob=rec.tobytes()
        buf=np.frombuffer(blob,'u1').reshape(-1,64)
        assert len(blob)==64*len(rec) and np.array_equal(buf[:,48:],original[:,48:])
        x=compare(model,blob,q)[1]
        energy=[]
        for j,(key,left,right) in enumerate(fields):
            width=(right-left)*5
            prefix=model[key+'_proj'][:,:width]
            y=normalize(normalize(q[key]-model[key+'_mean'])@prefix).astype(float)
            if arm=='pad':
                v=np.unpackbits(buf[:,left:left+width//8],axis=1).astype(float)*2-1
                assert not buf[:,left+width//8:right].any()
            else:
                v=decode(buf[:,left:right]).astype(float)
                n=(v!=0).sum(1)
                assert np.array_equal(expected[j],n)
                fraction=(y*y)@(v==0).T
                assert fraction.min()>=0 and fraction.max()<1.00001
                energy.append(fraction)
                group,cat,angle=label
                logs.append(dict(arm=arm,group=group,category=cat,start=angle,key=key,
                    records=len(v),width=width,minimum=n.min(),mean=n.mean(),maximum=n.max(),
                    empty=(n==0).sum(),mate_masked=fraction[np.arange(len(y)),np.arange(len(y))//2].mean()))
            x[:,:,j]=y@normalize(v).T
        return np.dstack([x]+energy) if arm.endswith('_energy') else x

    prior=[r for r in table('kiss-metric') if r['arm']=='assisted_full']
    for arm in ['full','pad','agree','strong','agree_energy','strong_energy']:
        x=matrix(train,arm,('train','all',0))
        calibration=[matrix(d,arm,('cal',str(i),0)) for i,d in enumerate(cal)]
        panels={key:matrix(v,arm,key) for key,v in test.items()}
        scale=StandardScaler().fit(x.reshape(-1,x.shape[-1]))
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
                if arm=='full':
                    ref,=[r for r in prior if r['category']==cat and r['start']==str(angle) and
                          r['scope']==row['scope']]
                    assert all(str(val)==ref[k] for k,val in row.items())
                    assert t==float(ref['t']) and h==float(ref['h'])
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
    assert len(rows)==264 and len(logs)==232
    save(ROOT/'trit.csv',rows)
    save(ROOT/'trit-retained.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
