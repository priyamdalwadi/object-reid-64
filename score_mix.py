"""Shared-gallery score fusion on the ALOI development panels."""
from query_warp import (np,csv,BASE,ROOT,threadpool_limits,run,combine,corrected,
                        calibrate,audit,outcomes,save,MASK)
from soft_tail import fit_arm


def main():
    prior={(r['rule'],r['arm'],r['panel'],r['scope']):r
           for r in csv.DictReader((BASE/'soft-tail.csv').open())}
    rows=[]
    def observe(i,fit,bank,large,widths):
        for family in ('original','asinh'):
            heads=[]
            labels=[]
            for name,rule,a in [('native','native',1),('max',np.max,2)]:
                arg=(family,a if family=='asinh' else 0)
                model,kwargs=fit_arm([combine(v,rule) for v in fit],None,None,arg,{})
                heads.append(corrected(model,bank,rule,**kwargs))
                labels.append((name,family+str(a) if arg[1] else family))
            for w in (0,.25,.5,.75,1):
                scores=[]
                for (data,_,_),x,y in zip(bank,*heads):
                    valid=data[1]
                    assert np.array_equal(x!=MASK,valid) and np.array_equal(y!=MASK,valid)
                    assert np.isfinite(x[valid]).all() and np.isfinite(y[valid]).all()
                    score=np.full_like(x,MASK)
                    score[valid]=(1-w)*x[valid]+w*y[valid]
                    scores.append(score)
                block,t,h=calibrate(scores)
                hit,err,_=outcomes(block,t,h)
                if w==0:
                    ref,base=hit,err
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h)
                    d.update(large=large[:n].sum(),large_hits=(hit&large)[:n].sum())
                    if w in (0,1):
                        old=prior[(*labels[int(w)],str(i),scope)]
                        assert all(d[k]==int(old[k]) for k in d)
                    d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                             added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum())
                    rows.append(dict(panel=i,family=family,w=w,scope=scope,t=t,h=h,
                                     native_sd=x[valid].std(),max_sd=y[valid].std(),**d))
                print(i,family,w,d['correct'],d['unknown'],flush=True)
    run(observe)
    assert len(rows)==60
    save(ROOT/'score-mix.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
