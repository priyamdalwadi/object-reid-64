"""From CameraLab after pair_stack."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits,
                        Both,train,verify,update)
from pair_retrain import corrected
from probe_interaction import training


from time import perf_counter


def offsets(source,target,center,original,fold,checks):
    x,w,mu,sd=training(source,target)
    y=np.vstack([v[2]['cyclic'] for v in source+target])-center
    p=w/w.sum()
    assert np.allclose(y.T@p,0)
    assert np.allclose(np.linalg.norm(x[:,1:],axis=1),1,atol=1e-10)
    z=(x[:,0]-mu[0])/sd
    bank=x[:,1:].copy()
    dot=bank@bank.T
    def trace(a):
        return p@a.diagonal()-p@a@p
    initial=trace(dot)
    for mode,tau in [('linear',1)]+[(m,t) for t in (1,.25) for m in ('rbf','sum','matched')]:
        name='linear' if mode=='linear' else mode+str(tau)
        def build(q):
            if mode=='linear':
                return q
            r=np.exp((q-1)/tau)
            return r if mode=='rbf' else r+q
        neural=build(dot)
        scale=initial/trace(neural) if mode=='matched' else 1.
        k=neural*scale+np.outer(z,z)
        col=p@k
        grand=col@p
        g=k-col[None]-col[:,None]+grand
        assert np.allclose(g@p,0,atol=1e-10)
        coef=np.linalg.solve(g+np.diag(.1/w),y)
        assert np.allclose(coef.sum(0),0,atol=1e-8)
        def predict(a):
            assert np.allclose(np.linalg.norm(a[:,1:],axis=1),1,atol=1e-10)
            raw=scale*build(a[:,1:]@bank.T)+np.outer((a[:,0]-mu[0])/sd,z)
            result=(raw-col-(raw@p)[:,None]+grand)@coef
            if mode=='linear':
                ref=(a-mu)@original
                assert np.allclose(ref,result,atol=1e-8,rtol=0)
                return ref
            return result
        pred=predict(x)
        assert np.allclose(pred,g@coef,atol=1e-8,rtol=0)
        example=x[0:1]
        assert np.allclose(predict(example),pred[:1])
        times=[]
        for _ in range(25):
            t=perf_counter()
            predict(example)
            times.append((perf_counter()-t)*1000)
        rmse=np.sqrt(p@((y-pred)**2))
        checks.append(dict(fold=fold,model=name,n=len(x),trace=trace(neural)*scale,
                           size=sum(a.nbytes for a in [bank,z,p,col,coef]),gram=g.nbytes,
                           median_ms=np.median(times),raw=rmse[0],confidence=rmse[1]))
        yield name,predict


def run():
    prefix='offset-kernel'
    gs.rows,gs.audit=[],[]
    logs,checks,diagnostics=[],[],[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Both()):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        primary=train(source,target,ids,center,mu,maps['both'],fold,checks)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        original_head=verify(source,target,ids,center,mu,maps['both'],fold,[],spins)
        losses=[]
        before={}
        for mode,predict in offsets(source,target,center,maps['both'],fold,losses):
            for name in ['all96','mine96']:
                arm=name+'_spread_1' if mode=='linear' else name+'_'+mode
                def process(v):
                    return corrected(update(v,primary[name+'_secondary'],mu,maps['both'],predict),original_head)
                tests={k:process(v) for k,v in panels.items()}
                gs.observe(fold,arm,list(map(process,cal)),tests)
                gate=gs.audit[-2]
                for k,(s,m,c,right,probe) in tests.items():
                    ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                    hit=ok[:,:44]&right
                    err=ok[:,44:]
                    blob=panels[k][2]['blob']
                    if mode=='linear':
                        before[name,k]=hit,err,s,right,blob
                    oldhit,olderr,raw,rank,stored=before[name,k]
                    assert np.array_equal(s.argmax(2),raw.argmax(2))
                    assert np.allclose(s-s[:,:,:1],raw-raw[:,:,:1])
                    assert np.array_equal(rank,right) and blob==stored and len(blob)==64*len(s)
                    logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],
                        known=hit.size,absent=err.size,correct=hit.sum(),unknown=err.sum(),
                        gained=(hit&~oldhit).sum(),lost=(~hit&oldhit).sum(),
                        added=(err&~olderr).sum(),prevented=(~err&olderr).sum()))
        diagnostics.extend(losses)
    save(ROOT/f'{prefix}-loss.csv',diagnostics)
    for control in ['all96_spread_1','mine96_spread_1']:
        old=[r for r in table('pair-stack') if r['arm']==control]
        new=[r for r in gs.rows if r['arm']==control]
        assert len(old)==len(new)==64
        assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==896 and len(gs.audit)==56
    for a in gs.audit:
        if a['role']=='hindsight':
            rows=[r for r in gs.rows if r['scope']=='all' and r['fold']==a['fold'] and r['arm']==a['arm']]
            def total(key):
                return sum(r[key] for r in rows)
            assert all(total(k)==a[k] for k in ['known','absent','pairs'])
            if total('unknown')<=a['budget'] and total('false_pairs')<=a['cap']:
                assert total('correct')<=a['correct']
    save(ROOT/f'{prefix}.csv',gs.rows)
    save(ROOT/f'{prefix}-audit.csv',gs.audit)
    save(ROOT/f'{prefix}-paired.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
