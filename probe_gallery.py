"""Run in CameraLab after probe_split."""
from probe_offset import samples,regression,gs,np,table,ROOT,save,threadpool_limits
from gallery_center import scores


def enrich(entry,z,u):
    (s,m,c,right,probe),x,y=entry
    secondary=scores(u,0)[0]
    n=len(s)
    idx=2*probe+np.arange(2*n)%2
    winner=s.argmax(2)
    keep=np.arange(22)!=winner[:,:,None]
    raw,other=[a[keep].reshape(n,2*n,21) for a in (s,secondary)]
    ctx=np.stack([raw.mean(2),raw.std(2),other.mean(2),other.std(2),
                  raw.max(2),other.max(2)],axis=-1)
    assert np.allclose(raw.max(2),np.sort(s,axis=2)[:,:,-2])
    assert np.isfinite(c).all()
    assert np.allclose(c,secondary[~keep].reshape(n,2*n)+.5*(s.max(2)-raw.max(2)))
    q=idx[:,:44]
    assert np.array_equal(m[:,:44],np.broadcast_to(
        np.arange(22)!=np.arange(44)[:,None]//2,(n,44,22)))
    known=z[q,q//2]
    lead=known-np.where(m[:,:44],s[:,:44],-np.inf).max(2)
    genuine=u[q,q//2]+.5*lead
    def avg(v,i):
        counts=np.bincount(i.ravel())
        assert np.all(counts==v.shape[1]//2)
        return np.bincount(i.ravel(),weights=v.ravel())/counts
    y['cyclic']=.5*np.column_stack([avg(known,q)+avg(s[:,44:].max(2),idx[:,44:]),
                                  avg(genuine,q)+avg(c[:,44:],idx[:,44:])])
    y['ctx']=ctx
    return entry


def fit(source,target):
    def select(panels,k):
        return [(b,x,y[k]) for b,x,y in panels]
    configs={}
    for name,k in [('mid',.5),('cyclic','cyclic')]:
        maps,mu,center=regression(select(source,k),select(target,k),.1,True)
        configs[name]=(maps['both'],np.zeros(6),np.zeros(6))
    panels=source+target
    n=sum(len(x) for _,x,_ in source)
    x=np.vstack([v[1] for v in panels])
    w=np.r_[np.full(n,126/n),np.full(len(x)-n,126/(len(x)-n))]
    scale=np.ones(len(mu))
    scale[0]=np.sqrt(w@((x[:,0]-mu[0])**2)/252)
    x=(x-mu)/scale
    truth=np.concatenate([y['cyclic'][:,1] for _,_,y in panels])-center[1]
    # Within a query only context changes. Sum its first two moments instead
    # of expanding each 1537-vector once per gallery.
    means,second=[],np.zeros((6,6))
    offset=0
    for (_,_,_,_,probe),features,y in panels:
        count=len(features)
        idx=2*probe+np.arange(count)%2
        ctx=y['ctx']
        weight=np.where(np.arange(count)<44,.5/22,.5/(len(probe)-22))
        assert np.allclose(np.bincount(idx.ravel(),weights=np.broadcast_to(weight,idx.shape).ravel()),1)
        first=np.zeros((count,6))
        np.add.at(first,idx,ctx*weight[None,:,None])
        means.append(first)
        freq=w[offset+idx]*weight[None,:]
        second+=ctx.reshape(-1,6).T@(ctx*freq[:,:,None]).reshape(-1,6)
        offset+=count
    mean=np.vstack(means)
    cm=w@mean/252
    cov=second-252*np.outer(cm,cm)
    sd=np.sqrt(cov.diagonal()/252)
    assert sd.min()>1e-6 and offset==len(x)
    cov=cov/np.outer(sd,sd)
    context=(mean-cm)/sd
    gram=(x.T*w)@x
    cross=(x.T*w)@context
    for name,k in [('moments',4),('maxima',6)]:
        g=np.block([[gram,cross[:,:k]],[cross[:,:k].T,cov[:k,:k]]])
        rhs=np.hstack([x,context[:,:k]]).T@(w*truth)
        coef=np.linalg.solve(g+.1*np.eye(len(g)),rhs)
        a=maps['both'].copy()
        a[:,1]=coef[:len(mu)]/scale
        beta=np.zeros(6)
        beta[:k]=coef[len(mu):]/sd[:k]
        configs[name]=a,beta,cm
    return mu,configs


def run():
    gs.rows,gs.audit=[],[]
    logs=[]
    for fold,source,target,cal,panels in samples([.5],enrich):
        mu,configs=fit(source,target)
        for arm,(coef,beta,cm) in configs.items():
            logs.append(dict(fold=fold,arm=arm,**{f'b{i}':v for i,v in enumerate(beta)}))
            def adjust(v):
                (s,m,c,right,probe),x,y=v
                idx=2*probe+np.arange(len(x))%2
                shift=(x-mu)@coef
                raw=s-shift[idx,0,None]
                conf=c-shift[idx,1]-(y['ctx']-cm)@beta
                assert np.array_equal(s.argmax(2),raw.argmax(2))
                if arm!='mid':
                    assert np.array_equal(coef[:,0],configs['cyclic'][0][:,0])
                return raw,m,conf,right,probe
            gs.observe(fold,arm,list(map(adjust,cal)),{k:adjust(v) for k,v in panels.items()})
    old=[r for r in table('probe-split') if r['arm']=='mid']
    new=[r for r in gs.rows if r['arm']=='mid']
    assert len(old)==len(new)==64
    assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items() if k!='arm')
    assert len(gs.rows)==64*len(configs) and len(gs.audit)==4*len(configs)
    for a in gs.audit:
        if a['role']=='hindsight':
            rows=[r for r in gs.rows if r['scope']=='all' and r['fold']==a['fold'] and r['arm']==a['arm']]
            def total(key):
                return sum(r[key] for r in rows)
            assert all(total(k)==a[k] for k in ['known','absent','pairs'])
            if total('unknown')<=a['budget'] and total('false_pairs')<=a['cap']:
                assert total('correct')<=a['correct']
    save(ROOT/'probe-gallery.csv',gs.rows)
    save(ROOT/'probe-gallery-audit.csv',gs.audit)
    save(ROOT/'probe-gallery-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
