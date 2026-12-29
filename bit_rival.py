"""From CameraLab after probe_gallery."""
from probe_gallery import enrich,samples,regression,gs,np,table,ROOT,save,threadpool_limits
from scipy.optimize import minimize
from scipy.special import expit


def bits(y):
    buf=np.frombuffer(y['blob'],'u1').reshape(-1,64)
    return np.unpackbits(np.hstack([buf[:,:24],buf[:,32:48]]),axis=1)*2.-1.


def center(v):
    return np.hstack([a-a.mean(1,keepdims=True) for a in np.split(v,[192],axis=1)])


def pairs(v,centered):
    _,_,y=v
    q,b=y['query'],bits(y)
    i=np.arange(len(q))
    mate=i//2
    z=y['raw'].copy()
    z[i,mate]=-np.inf
    j=z.argmax(1)
    assert (mate!=j).all()
    a,c=q*b[mate],q*b[j]
    if centered:
        a,c=center(a),center(c)
    return a-c,y['secondary'][i,mate]-y['secondary'][i,j],j


def train(source,target,centered,penalty):
    data=[pairs(v,centered) for v in source+target]
    x=np.vstack([v[0] for v in data])
    offset=np.concatenate([v[1] for v in data])
    n=sum(len(v[1]) for v in source)
    assert n==504 and len(x)-n in [1536,1560]
    w=np.r_[np.full(n,126/n),np.full(len(x)-n,126/(len(x)-n))]
    def loss(a):
        z=-offset-x@a
        return w@np.logaddexp(0,z)+.5*penalty*(a@a),penalty*a-x.T@(w*expit(z))
    start=np.zeros(320)
    rng=np.random.default_rng(2026)
    for _ in range(4):
        d=rng.normal(size=320)
        fd=(loss(start+1e-6*d)[0]-loss(start-1e-6*d)[0])/2e-6
        assert abs(fd-loss(start)[1]@d)<1e-5
    opt=minimize(loss,start,jac=True,method='L-BFGS-B',options=dict(ftol=1e-14,gtol=1e-9))
    assert opt.success and abs(opt.jac).max()<1e-5
    coef=center(opt.x[None])[0] if centered else opt.x
    for (_,_,y),(design,_,j) in zip(source+target,data):
        scores=(y['query']*coef)@bits(y).T
        i=np.arange(len(j))
        assert np.allclose(scores[i,i//2]-scores[i,j],design@opt.x)
    return coef


def run():
    gs.rows,gs.audit=[],[]
    logs=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True):
        def select(g):
            return [(b,x,y['cyclic']) for b,x,y in g]
        maps,mu,_=regression(select(source),select(target),.1,True)
        configs={'cyclic':np.zeros(320)}
        for centered,name in [(True,'center'),(False,'free')]:
            for penalty in [1.,.1]:
                configs[name+str(int(penalty*10))]=train(source,target,centered,penalty)
        for arm,coef in configs.items():
            def adjust(v,key=None):
                (s,m,c,right,probe),x,y=v
                idx=2*probe+np.arange(len(x))%2
                win=(np.arange(len(s))[:,None]+s.argmax(2))%len(s)
                residual=((y['query']*coef)@bits(y).T)[idx,win]
                shift=(x-mu)@maps['both']
                raw=s-shift[idx,0,None]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                if key:
                    good=residual[:,:44][right]
                    bad=residual[:,44:]
                    logs.append(dict(fold=fold,arm=arm,category=key[0],start=key[1],
                        good=good.size,bad=bad.size,genuine=good.sum(),unknown=bad.sum(),
                        norm=np.linalg.norm(coef)))
                return raw,m,c-shift[idx,1]+residual,right,probe
            gs.observe(fold,arm,list(map(adjust,cal)),{k:adjust(v,k) for k,v in panels.items()})
    old=[r for r in table('probe-gallery') if r['arm']=='cyclic']
    new=[r for r in gs.rows if r['arm']=='cyclic']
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
    save(ROOT/'bit-rival.csv',gs.rows)
    save(ROOT/'bit-rival-audit.csv',gs.audit)
    save(ROOT/'bit-rival-shift.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
