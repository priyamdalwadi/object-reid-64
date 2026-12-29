"""Training-only width-change weighting with unchanged ID30 tail fractions."""
from query_warp import (np,BASE,ROOT,csv,save,threadpool_limits,run,evaluate,
                        train,samples,optimize,combine,audit,outcomes)


def fit_flags(fit,widths):
    assert widths.shape==(128,4)
    eligible=np.vstack([d[1][np.arange(64),np.arange(64)//2].reshape(32,2) for d in fit])
    assert (widths[:,1::2][eligible]>0).all()
    assert (widths[eligible.any(1),::2]>0).all()
    w=np.log(widths.clip(1))
    extreme=abs(w[:,1::2]-w[:,::2].mean(1,keepdims=True))>=np.log(2)
    return (extreme&eligible).any(1),eligible


def weighted(fit,flag,eligible,mult,both,log):
    base=train(fit)
    groups=samples(fit,base[2])
    for pos,name in [(True,'positive'),(False,'negative')]:
        x,w,q,g=groups[pos]
        assert np.array_equal(np.unique(q),np.flatnonzero(eligible.any(1)))
        if pos:
            assert np.array_equal(np.bincount(q,minlength=128),eligible.sum(1))
            w=1/np.bincount(q)[q]
            w=w/w.sum()
        if mult>1 and (pos or both):
            w=w*np.where(flag[q],mult,1)
            w=w/w.sum()
        assert np.isclose(w.sum(),1) and (w>0).all()
        mass=np.bincount(q,weights=w,minlength=128)
        log[name+'_mass']=mass[flag].sum()
        log[name+'_effective']=1/(mass@mass)
        groups[pos]=x,w,q,g
    return optimize(groups,base,{False:.05,True:.30},log,by_id=True)


def main():
    arms=[(1,False),(2,False),(4,False),(2,True),(4,True)]
    def fit_arm(data,flag,eligible,arg,log):
        mult,both=arg
        return weighted(data,flag,eligible,mult,both,log),{}
    names=['original','positive2','positive4','both2','both4']
    study(dict(zip(names,arms)),fit_arm,'width-weight')


def study(arms,fit_arm,stem):
    prior={(r['rule'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'query-warp.csv').open())}
    rows=[]
    logs=[]
    def observe(i,fit,bank,large,widths):
        flag,eligible=fit_flags(fit,widths)
        for name,rule in [('native','native'),('max',np.max)]:
            data=[combine(d,rule) for d in fit]
            for arm,arg in arms.items():
                log=dict(panel=i,rule=name,arm=arm,eligible=eligible.any(1).sum(),flagged=flag.sum())
                head,kwargs=fit_arm(data,flag,eligible,arg,log)
                logs.append(log)
                block,t,h=evaluate(head,bank,rule,**kwargs)
                hit,err,info=outcomes(block,t,h)
                win=np.where(info[2]>info[3],info[1][:,:,-1],-1)
                if arm=='original':
                    ref,base,leader=hit,err,win
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h)
                    d.update(large=large[:n].sum(),large_hits=(hit&large)[:n].sum())
                    if arm=='original':
                        assert all(d[k]==int(prior[name,scope,str(i)][k]) for k in d)
                    d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                             large_gain=(hit&~ref&large)[:n].sum(),large_loss=(~hit&ref&large)[:n].sum(),
                             added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum(),
                             known_swaps=(leader[:n,:44]!=win[:n,:44]).sum(),
                             unknown_swaps=(leader[:n,44:]!=win[:n,44:]).sum())
                    rows.append(dict(panel=i,rule=name,arm=arm,scope=scope,t=t,h=h,**d))
                print(i,name,arm,d['correct'],d['unknown'],flush=True)
    run(observe)
    assert len(rows)==12*len(arms) and len(logs)==6*len(arms)
    save(ROOT/f'{stem}.csv',rows)
    save(ROOT/f'{stem}-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
