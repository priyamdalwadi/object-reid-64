"""From CameraLab after gate_sweep."""
import gate_sweep as gs
from query_margin import (prepare,combine,normalize,np,ROOT,table,save,threadpool_limits,
                          head,FIELDS,project,batch,residuals)
from segment import metric,moments


def landmarks(train_panels,fold,coverage):
    cats=np.concatenate([np.repeat(cat,len(d['low'])) for (cat,a),d in train_panels.items() if a==0])
    n=len(cats)//4
    assert n==[192,195][fold]
    drop=np.arange(4*n-768)
    indices=np.delete(np.arange(4*n),4*(n-len(drop)+drop)+drop%4)
    assert len(set(indices))==768 and (np.bincount(indices%4)==192).all()
    for cat in np.unique(cats):
        for i in range(4):
            coverage.append(dict(fold=fold,category=cat,angle=90*i,
                views=((cats[indices]==cat)&(indices%4==i)).sum()))
    return {k:np.vstack([d[k] for (_,a),d in train_panels.items() if a==0])[indices]
            for k,_,_ in FIELDS}


def mapping(raw,mu,tau,fold,arm,k,logs):
    ref=normalize((raw-mu).astype(float))
    assert len(np.unique(ref,axis=0))==768
    def kernel(x):
        z=x@ref.T
        return z if tau is None else np.exp((z-1)/tau)
    gram=kernel(ref)
    val,u=np.linalg.eigh(gram)
    assert val.min()>-1e-6
    w=(u/np.sqrt(val+.01))@u.T
    assert np.allclose(w@(gram+.01*np.eye(768))@w,np.eye(768),atol=1e-7)
    logs.append(dict(fold=fold,arm=arm,key=k,condition=(val.max()+.01)/(val.min()+.01),
                     effective=val.sum()**2/(val@val)))
    def apply(x):
        z=kernel(normalize((x-mu).astype(float)))
        return (z@w).astype('f'),z.max(1).mean()
    return apply


def run():
    refs=[]
    model,transforms,train,cal,halves=prepare(reference_output=refs)
    gs.rows,gs.audit=[],[]
    logs,coverage,sims=[],[],[]
    for fold in range(2):
        panels=halves[1-fold]
        anchors=landmarks(panels,fold,coverage)
        for arm,tau in [('full',None),('linear',None),('smooth',1.),('local',.25)]:
            active=dict(model)
            maps={}
            bank={}
            for k,_,width in FIELDS:
                mu=model[k+'_mean']
                if arm=='full':
                    active[k+'_proj']=transforms[fold,'blend',k]
                    maps[k]=lambda x:(x,0.)
                else:
                    maps[k]=mapping(anchors[k],mu,tau,fold,arm,k,logs)
                apply=maps[k]
                target={key:apply(d[k])[0] for key,d in panels.items()}
                if arm!='full':
                    src=apply(train[k])[0]
                    mean=src.mean(0)
                    active[k+'_mean']=mean
                    def pool(v):
                        return np.average([moments(normalize((x-mean).astype(float))) for x in v],
                                          axis=0,weights=list(map(len,v)))
                    a=pool(list(np.split(src,6))+[apply(d[k])[0] for d in refs])
                    b=pool(list(target.values()))
                    lam,u,_=metric(*((a+b)/2))
                    p=np.random.default_rng(2026).normal(size=(768,[256,128][k=='sig'])).astype('f')
                    active[k+'_proj']=(((u*np.sqrt(lam))@u.T)@p).astype('f')
                raw=np.vstack([x for (_,angle),x in target.items() if angle==0])
                bank[k]=normalize(project(active,k,raw)[:,:width]).astype(float)
            res=residuals(bank)
            def make(d,info=None):
                new=dict(lab=d['lab'])
                for key,fn in maps.items():
                    new[key],value=fn(d[key])
                    if info and arm!='full':
                        sims.append(dict(fold=fold,arm=arm,key=key,category=info[0],start=info[1],
                                         mean_best=value))
                return batch(active,bank,res,new,[])['centroid']
            x,y=make(train)
            primary,secondary=head(x),head(y)
            def score(d,info=None):
                a,b=make(d,info)
                return combine(primary(a),secondary(b))[0]['scaled_score']
            gs.observe(fold,arm,list(map(score,cal)),{k:score(d,k) for k,d in halves[fold].items()})
    old=[r for r in table('gate-sweep') if r['arm']=='centroid']
    new=[r for r in gs.rows if r['arm']=='full']
    assert len(old)==len(new)==64
    for a,b in zip(old,new):
        assert all(str(v)==a[k] for k,v in b.items() if k!='arm')
    assert len(gs.rows)==256 and len(gs.audit)==16
    for suffix,rows in [('',gs.rows),('-audit',gs.audit),('-fit',logs),('-coverage',coverage),('-scores',sims)]:
        save(ROOT/('kernel-view'+suffix+'.csv'),rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
