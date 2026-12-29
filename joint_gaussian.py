"""Run from CameraLab after kiss_metric."""
from scipy.linalg import cho_solve, solve_triangular
from mask_energy import diagnostic
from collections import defaultdict
from kiss_metric import (split,coverage,table,read,subset,datasets,np,save,ROOT,metric,
    StandardScaler,scores,evaluate,threadpool_limits,rotate,ANGLES,fit,compare,normalize,pack,csv)


def build(y,b,ridge):
    n,d=b.shape
    assert n==252 and y.shape==(504,d)
    b=b/np.sqrt(d)
    mu=np.r_[y.mean(0),b.mean(0)]
    y=y-mu[:d]
    b=b-mu[d:]
    same=np.arange(2*n)//2
    i,j=np.where((same[:,None]//42==np.arange(n)//42)&(same[:,None]!=np.arange(n)))
    assert len(i)==504*41 and (np.bincount(i)==41).all() and (np.bincount(j)==82).all()
    def cov(a,g):
        z=np.column_stack([a,g])
        return z.T@z/len(z)
    pos=cov(y,b[same])
    neg=cov(y[i],b[j])
    for k in [slice(d),slice(d,None)]:
        assert np.allclose(pos[k,k],neg[k,k],rtol=0,atol=1e-12)
    eye=np.eye(2*d)
    shift=ridge*np.trace(pos)/(2*d)
    lp,ln=[np.linalg.cholesky(c+shift*eye) for c in (pos,neg)]
    M=.5*(cho_solve((ln,True),eye)-cho_solve((lp,True),eye))
    offset=np.log(np.diag(ln)).sum()-np.log(np.diag(lp)).sum()
    assert np.allclose(M,M.T)
    def score(y,b):
        q=y-mu[:d]
        g=b/np.sqrt(d)-mu[d:]
        left=(q@M[:d,:d]*q).sum(1)
        right=(g@M[d:,d:]*g).sum(1)
        return left[:,None]+right[None,:]+2*(q@M[:d,d:])@g.T+offset
    pair=np.column_stack([y[:8],b[:8]])
    def energy(L):
        return np.square(solve_triangular(L,pair.T,lower=True)).sum(0)
    direct=.5*(energy(ln)-energy(lp))+offset
    actual=score(y[:8]+mu[:d],(b[:8]+mu[d:])*np.sqrt(d)).diagonal()
    assert np.allclose(actual,direct,rtol=1e-9,atol=1e-10)
    return score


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
    source=fetch(order[:,80:])
    roles=[set(v.ravel()) for v in np.split(fam,[40,80],axis=1)]
    assert sum(map(len,roles))==len(set.union(*roles)) and len(roles[-1])==251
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

    scorers={}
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
            for ridge in [1,10]:
                if d is source:
                    scorers[key,ridge]=build(y,b,ridge)
                features.append(scorers[key,ridge](y,b))
        v=np.dstack([x]+features)
        assert np.isfinite(v).all()
        return v

    matrix(source)
    prior=[r for r in table('kiss-metric') if r['arm']=='assisted_full']
    fitted=matrix(train)
    cal_inputs=list(map(matrix,cal))
    test_inputs={key:matrix(v) for key,v in test.items()}
    diagnostics=[]
    for arm,extra in [('full',[]),('joint1',[15,17]),('joint10',[16,18])]:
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
    assert len(rows)==96
    save(ROOT/'joint-gaussian.csv',rows)
    save(ROOT/'joint-gaussian-budget.csv',diagnostics)
    save(ROOT/'joint-gaussian-weights.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
