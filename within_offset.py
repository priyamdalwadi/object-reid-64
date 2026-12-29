"""From CameraLab after pair_stack."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits,
                        Both,train,verify,update)
from pair_retrain import corrected
from probe_interaction import training


def offsets(source,target,spins,center,original,fold,checks):
    x,w,mu,sd=training(source,target)
    y=np.vstack([v[2]['cyclic'] for v in source+target])-center
    x=x-mu
    x[:,0]/=sd
    mass=np.bincount(spins,weights=w)
    assert np.allclose(mass[:252],.5) and np.allclose(mass[252:],126/(len(mass)-252))
    assert np.all(np.bincount(spins)[:252]==2) and np.all(np.bincount(spins)[252:]==8)
    def mean(a):
        sums=np.zeros((len(mass),a.shape[1]))
        np.add.at(sums,spins,a*w[:,None])
        return sums/mass[:,None]
    bx,by=mean(x),mean(y)
    dx,dy=x-bx[spins],y-by[spins]
    assert np.allclose(mean(dx),0) and np.allclose(mean(dy),0)
    a,b=(dx.T*w)@dx,(bx.T*mass)@bx
    c,d=(dx.T*w)@dy,(bx.T*mass)@by
    assert np.allclose(a+b,(x.T*w)@x) and np.allclose(c+d,(x.T*w)@y)
    for weight in [1,0,.5,1.5,2]:
        g=weight*a+(2-weight)*b+.1*np.eye(len(mu))
        rhs=weight*c+(2-weight)*d
        coef=np.linalg.solve(g,rhs)
        assert np.allclose(g@coef,rhs)
        within=np.sqrt(w@((dy-dx@coef)**2)/252)
        between=np.sqrt(mass@((by-bx@coef)**2)/252)
        assert np.allclose(within**2+between**2,w@((y-x@coef)**2)/252)
        checks.append(dict(fold=fold,weight=weight,within_raw=within[0],within_conf=within[1],
                           between_raw=between[0],between_conf=between[1],norm=np.linalg.norm(coef)))
        coef[0]/=sd
        if weight==1:
            assert np.allclose(coef,original,atol=1e-9,rtol=0)
            coef=original
        yield weight,coef


def run():
    prefix='within-offset'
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
        for weight,coef in offsets(source,target,spins,center,maps['both'],fold,losses):
            for name in ['all96','mine96']:
                arm=name+'_spread_1' if weight==1 else name+'_w'+str(weight)
                def process(v):
                    return corrected(update(v,primary[name+'_secondary'],mu,coef),original_head)
                tests={k:process(v) for k,v in panels.items()}
                gs.observe(fold,arm,list(map(process,cal)),tests)
                gate=gs.audit[-2]
                for k,(s,m,c,right,probe) in tests.items():
                    ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                    hit=ok[:,:44]&right
                    err=ok[:,44:]
                    blob=panels[k][2]['blob']
                    if weight==1:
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
    assert len(gs.rows)==640 and len(gs.audit)==40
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
