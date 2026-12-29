"""From CameraLab after probe_gallery."""
from probe_gallery import enrich,samples,regression,gs,np,table,ROOT,save,threadpool_limits


def training(source,target):
    x=np.vstack([v[1] for v in source+target])
    n=sum(len(v[1]) for v in source)
    weights=np.r_[np.full(n,126/n),np.full(len(x)-n,126/(len(x)-n))]
    assert n==504 and len(x)-n in tuple(8*n for n in (131,132,134,154,156,159,161,192,195))
    mu=np.average(x,axis=0,weights=weights)
    sd=np.sqrt(np.average((x[:,0]-mu[0])**2,weights=weights)) or 1.
    return x,weights,mu,sd


def fit(source,target):
    _,_,mu,sd=training(source,target)
    def features(x,mode):
        a=np.tanh((x[:,:1]-mu[0])/sd)
        plus=[x]
        if mode in ['square','both']:
            plus.append(a*a)
        if mode in ['product','both']:
            plus.append(a*(x[:,1:]-mu[1:]))
        return np.hstack(plus)
    def solve(mode):
        def inputs(group):
            return [(b,features(x,mode),y['cyclic']) for b,x,y in group]
        maps,m,_=regression(inputs(source),inputs(target),.1,True)
        return lambda x:(features(x,mode)-m)@maps['both']
    return {arm:solve(arm) for arm in ['cyclic','square','product','both']}


def evaluate(build,prefix,prior='probe-gallery',control='cyclic',extra_inputs=None,target_hook=None):
    gs.rows,gs.audit=[],[]
    logs=[]
    for fold,source,target,cal,panels in samples([.5],enrich,extra_inputs,target_hook=target_hook):
        configs=build(source,target)
        before={}
        for arm,predict in configs.items():
            def adjust(v):
                (s,m,c,right,probe),x,_=v
                idx=2*probe+np.arange(len(x))%2
                shift=predict(x)
                assert np.allclose(shift[:1],predict(x[:1]))
                raw=s-shift[idx,0,None]
                conf=c-shift[idx,1]
                assert np.array_equal(s.argmax(2),raw.argmax(2))
                assert np.allclose(s-s[:,:,:1],raw-raw[:,:,:1])
                return raw,m,conf,right,probe
            tests={k:adjust(v) for k,v in panels.items()}
            gs.observe(fold,arm,list(map(adjust,cal)),tests)
            gate=gs.audit[-2]
            assert gate['role']=='cal'
            for k,(s,m,c,right,probe) in tests.items():
                idx=2*probe+np.arange(probe.shape[1])%2
                thin=panels[k][1][idx,0]<np.log(.5)
                if extra_inputs is not None:
                    thin=np.rint(4*panels[k][1][idx,-1]).astype(int)
                    assert thin.min()>=0 and thin.max()<=4
                accepted=(s.max(2)>=gate['t'])&(c>=gate['h'])
                hit=accepted[:,:44]&right
                err=accepted[:,44:]
                if arm==control:
                    before[k]=hit,err
                oldhit,olderr=before[k]
                for h in np.unique(thin) if extra_inputs is not None else (0,1):
                    a=thin[:,:44]==h
                    b=thin[:,44:]==h
                    logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h,
                        known=a.sum(),correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),
                        lost=(a&~hit&oldhit).sum(),unknown=(b&err).sum(),absent=b.sum(),
                        added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
    old=[r for r in table(prior) if r['arm']==control]
    new=[r for r in gs.rows if r['arm']==control]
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
    if extra_inputs is not None:
        for row in logs:
            row['support']=row.pop('thin')
    save(ROOT/f'{prefix}.csv',gs.rows)
    save(ROOT/f'{prefix}-audit.csv',gs.audit)
    save(ROOT/f'{prefix}-paired.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        evaluate(fit,'probe-interaction')
