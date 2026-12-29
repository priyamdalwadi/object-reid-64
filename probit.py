"""Run from CameraLab after kiss_metric."""
from scipy.special import log_ndtr
from mask_energy import diagnostic
from collections import defaultdict
from kiss_metric import (split,coverage,table,read,subset,datasets,np,save,ROOT,metric,
    StandardScaler,scores,evaluate,threadpool_limits,rotate,ANGLES,fit,compare,normalize,pack,csv)


def contrasts(y,b):
    width=y.shape[1]
    assert np.allclose((y*y).sum(1),1,atol=1e-6)
    signs=np.where(y>=0,1.,-1.)
    rate=(1-signs@b.T/width)/2
    energy=((y*y).sum(1)[:,None]-((y*y)*signs)@b.T)/2
    result=[rate,energy]
    a=y[:5,None]
    g=b[None,:5]
    bad=(a>=0)!=(g>=0)
    assert np.allclose(rate[:5,:5],bad.mean(2))
    assert np.allclose(energy[:5,:5],(bad*a*a).sum(2))
    for r in [.5,.9]:
        z=y*(np.sqrt(width)*r/np.sqrt(1-r*r))
        plus,minus=log_ndtr(z),log_ndtr(-z)
        score=((plus+minus).sum(1)[:,None]+(plus-minus)@b.T)/(2*width)
        assert np.allclose(score[:5,:5],log_ndtr(z[:5,None]*g).mean(2))
        result.append(score)
    return result


def run():
    contrasts(np.eye(3),np.array([[1.,-1.,1.],[-1.,1.,-1.]]))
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

    def matrix(d):
        blob=pack(model,d,2)
        assert len(blob)==len(d['lab'])*16
        q=subset(d,slice(1,None,2))
        x=compare(model,blob,q)[1]
        buf=np.frombuffer(blob,'u1').reshape(-1,64)
        features=[]
        for j,(key,left,right) in enumerate(fields):
            b=np.unpackbits(buf[:,left:right],axis=1).astype(float)*2-1
            y=normalize(normalize(q[key]-model[key+'_mean'])@model[key+'_proj']).astype(float)
            assert np.allclose(y@b.T/np.sqrt(b.shape[1]),x[:,:,j])
            features.extend(contrasts(y,b))
        v=np.dstack([x]+features)
        assert np.isfinite(v).all()
        return v

    prior=[r for r in table('kiss-metric') if r['arm']=='assisted_full']
    fitted=matrix(train)
    cal_inputs=list(map(matrix,cal))
    test_inputs={key:matrix(v) for key,v in test.items()}
    diagnostics=[]
    for arm,extra in [('full',[]),('rate',[15,19]),('energy',[16,20]),
                     ('smooth',[17,18,21,22]),('all',list(range(15,23)))]:
        audit=defaultdict(list)
        def select(v):
            return np.ascontiguousarray(v[:,:,list(range(15))+extra])
        x=select(fitted)
        calibration=list(map(select,cal_inputs))
        panels={k:select(v) for k,v in test_inputs.items()}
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
                    ref,=[r for r in prior if r['category']==cat and r['start']==str(angle)
                          and r['scope']==row['scope']]
                    assert all(str(val)==ref[k] for k,val in row.items())
                    assert t==float(ref['t']) and h==float(ref['h'])
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
            audit[group].append(scores(z,0))
        for group,data in audit.items():
            diagnostics.append(diagnostic(arm,group,data))
        for ix,value in zip(list(range(15))+extra+[-1],w):
            logs.append(dict(arm=arm,index=ix,weight=value))
    assert len(rows)==220
    save(ROOT/'probit.csv',rows)
    save(ROOT/'probit-budget.csv',diagnostics)
    save(ROOT/'probit-weights.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
