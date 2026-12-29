"""From CameraLab after probe_offset_extract."""
import gate_sweep as gs
from query_margin import (prepare,combine,normalize,np,ROOT,table,save,threadpool_limits,
                          head,FIELDS,project,batch,residuals)
from dual_gate import split,subset


def labels(z,u):
    i=np.arange(len(z))
    mate=i//2
    masked=z.copy()
    masked[i,mate]=-np.inf
    a,b=np.argsort(-masked,kind='stable')[:,:2].T
    assert ((a!=mate)&(b!=mate)).all()
    pos=u[i,mate]+.5*(z[i,mate]-z[i,a])
    neg=u[i,a]+.5*(z[i,a]-z[i,b])
    return np.column_stack([z[i,mate]+z[i,a],pos+neg])*.5


def regression(source,target):
    def stack(panels):
        return np.vstack([v[1] for v in panels]),np.vstack([v[2] for v in panels])
    x0,y0=stack(source)
    x1,y1=stack(target)
    assert len(x0)==504 and len(x1) in (1536,1560)
    w=np.r_[np.full(len(x0),126/len(x0)),np.full(len(x1),126/len(x1))]
    x,y=np.vstack([x0,x1]),np.vstack([y0,y1])
    mu,center=np.average(x,axis=0,weights=w),np.average(y,axis=0,weights=w)
    sd=np.sqrt(np.average((x[:,0]-mu[0])**2,weights=w))
    scale=np.ones(len(mu))
    scale[0]=sd
    x=(x-mu)/scale
    out={'full':np.zeros((len(mu),2))}
    for arm,sl in [('aspect',slice(1)),('neural',slice(1,None)),('both',slice(None))]:
        a=x[:,sl]
        coef=np.linalg.solve((a.T*w)@a+np.eye(a.shape[1]),(a.T*w)@(y-center))
        padded=np.zeros_like(out['full'])
        padded[sl]=coef
        assert np.allclose(a@coef,x@padded)
        out[arm]=padded/scale[:,None]
    return out,mu,center


def run():
    wh=np.load(ROOT/'probe-wh.npy')
    codes=np.load(ROOT/'side-delta.npy')
    original=[]
    def attach(d,i):
        assert np.array_equal(d['lab'],codes[i,:16])
        result=dict(d,lab=np.column_stack([d['lab'],wh[i]]))
        if len(i)==2928:
            original.append(result)
        return result
    model,transforms,train,cal,halves=prepare(attach)
    order,fam,_=split()
    roles=[set(v.ravel()) for v in np.split(fam,[40,80],axis=1)]
    assert sum(map(len,roles))==len(set.union(*roles)) and len(roles[-1])==251
    extra=[subset(original[0],(ix[80:,None]*4+np.arange(4)).ravel()) for ix in order]
    gs.rows,gs.audit=[],[]
    logs=[]
    for fold in range(2):
        bank={}
        for k,_,width in FIELDS:
            model[k+'_proj']=transforms[fold,'blend',k]
            raw=np.vstack([d[k] for (_,angle),d in halves[1-fold].items() if angle==0])
            bank[k]=normalize(project(model,k,raw)[:,:width]).astype(float)
        res=residuals(bank)
        def make(d):
            clean=dict(d,lab=d['lab'][:,:16].astype('u1'))
            return batch(model,bank,res,clean,[])['centroid']
        x,y=make(train)
        primary,secondary=head(x),head(y)
        def sample(d):
            a,b=make(d)
            z,u=primary(a),secondary(b)
            size=d['lab'][1::2,16:]
            vectors=np.hstack([normalize((d[k][1::2]-model[k+'_mean']).astype(float))
                               for k,_,_ in FIELDS])/np.sqrt(2)
            x=np.column_stack([np.log(size[:,0]/size[:,1]),vectors])
            return combine(z,u)[0]['scaled_score'],x,labels(z,u)
        maps,mu,center=regression(list(map(sample,extra)),list(map(sample,halves[1-fold].values())))
        calibration=list(map(sample,cal))
        panels={k:sample(d) for k,d in halves[fold].items()}
        for arm,w in maps.items():
            def adjust(v,cat,angle,role):
                (s,m,c,right,probe),x,y=v
                shift=(x-mu)@w
                idx=2*probe+np.arange(len(x))%2
                raw=s-shift[idx,0,None]
                conf=c-shift[idx,1]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                assert np.allclose(raw-raw[:,:,:1],s-s[:,:,:1])
                for i,label in enumerate(['raw','confidence']):
                    logs.append(dict(fold=fold,arm=arm,role=role,category=cat,start=angle,
                        panel=len(s),field=label,n=len(x),lo=shift[:,i].min(),hi=shift[:,i].max(),
                        sse=((y[:,i]-center[i]-shift[:,i])**2).sum()))
                return raw,m,conf,right,probe
            gs.observe(fold,arm,[adjust(v,str(i),0,'cal') for i,v in enumerate(calibration)],
                       {k:adjust(v,*k,'development') for k,v in panels.items()})
    old=[r for r in table('gate-sweep') if r['arm']=='centroid']
    new=[r for r in gs.rows if r['arm']=='full']
    assert len(old)==len(new)==64
    for a,b in zip(old,new):
        assert all(str(v)==a[k] for k,v in b.items() if k!='arm')
    assert len(gs.rows)==256 and len(gs.audit)==16
    save(ROOT/'probe-offset.csv',gs.rows)
    save(ROOT/'probe-offset-audit.csv',gs.audit)
    save(ROOT/'probe-offset-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
