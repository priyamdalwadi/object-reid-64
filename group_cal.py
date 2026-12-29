"""Measure within-group gate transfer using only development matrices."""
from query_warp import (np,BASE,ROOT,csv,run,combine,calibrate,measurements,
                        audit,trials,outcomes,save,threadpool_limits)
from soft_tail import fit_arm
from validation_score import mix


def half(scores,p):
    ids=np.arange(p,140,2)
    rows=(ids[:,None]*2+[0,1]).ravel()
    return trials(scores[np.ix_(rows,ids)],70)


def thresholds(block):
    _,u,p=measurements([g[:2] for g in block])
    assert len(p)==3036*len(block) and len(u[0])==96*len(block)
    def cut(x,n):
        a=np.nextafter(np.sort(x)[-1-n],np.inf)
        assert (x>=a).sum()<=n
        return a
    return cut(p,len(p)*24//6116),cut(u[0]+.5*u[1],len(u[0])*2//236)


def main():
    prior={(int(r['panel']),r['scope']):r for r in csv.DictReader(
        (BASE/'score-mix.csv').open()) if r['family']=='asinh' and r['w']=='0.25'}
    rows=[]
    def observe(i,fit,bank,large,widths):
        heads=[]
        for rule,a in [('native',1),(np.max,2)]:
            head,kwargs=fit_arm([combine(d,rule) for d in fit],None,None,('asinh',a),{})
            heads.append((head,rule,kwargs))
        c,e=mix(heads,bank)
        full,t,h=calibrate([c,e])
        for scope,n in [('first',1),('all',140)]:
            row=prior[i,scope]
            assert (t,h)==(float(row['t']),float(row['h']))
            assert all(int(row[k])==v for k,v in audit(full[:n],'sum',t,h).items())
        for p in (0,1):
            block=half(e,p)
            internal,external=half(e,1-p),half(c,1-p)
            for name,source in [('original',None),('external',external),
                                ('internal',internal),('pool',internal+external)]:
                a,b=(t,h) if source is None else thresholds(source)
                hit,err,info=outcomes(block,a,b)
                if source is None:
                    ref,base,rank=hit,err,info[-1]
                assert np.array_equal(rank,info[-1])
                for scope,n in [('first',1),('all',70)]:
                    d=audit(block[:n],'sum',a,b)
                    assert d['correct']==hit[:n].sum() and d['unknown']==err[:n].sum()
                    d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                             added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum())
                    rows.append(dict(panel=i,held=p,arm=name,scope=scope,t=a,h=b,**d))
    run(observe)
    assert len(rows)==48
    save(ROOT/'group-cal.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
