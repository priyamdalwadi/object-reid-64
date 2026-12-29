"""Group-specific threshold diagnostics for the fixed within-group comparator."""
from panel_norm import (np,BASE,ROOT,csv,panels,maximum,trials,calibrate,
                        audit,outcomes,save,threadpool_limits)
from query_warp import measurements


def above(scores,budget):
    v=np.nextafter(np.sort(scores)[-1-budget],np.inf)
    assert (scores>=v).sum()<=budget
    return v


def main():
    prior={(int(r['panel']),r['scope'],r['budget']):r for r in csv.DictReader(
        (BASE/'identity-gate.csv').open()) if r['arm']=='within'}
    data={(i,s):x for i,s,x,*_ in panels()}
    cal=[trials(data[i,'cal'],40) for i in range(6)]
    floor=calibrate(cal)[0]
    peaks=np.concatenate([maximum(b) for b in cal])
    rows=[]
    for i,group in enumerate(cal):
        _,u,p=measurements([b[:2] for b in group])
        assert len(p)==68640 and len(u[0])==1440
        block=trials(data[i,'test'],42)
        for mode,t in [('pool',floor),('panel',above(p,274))]:
            gates=dict(pool1=above(peaks,1),pool0=above(peaks,0),panel0=above(maximum(group),0))
            if mode=='panel':
                gates['exposures']=above(u[0]+.5*u[1],12)
            for name,h in gates.items():
                hit,err,_=outcomes(block,t,h)
                if mode=='pool' and name=='pool1':
                    ref,base=hit,err
                for scope,n in [('first',1),('all',42)]:
                    d=audit(block[:n],'sum',t,h)
                    assert d['correct']==hit[:n].sum() and d['unknown']==err[:n].sum()
                    if mode=='pool' and name.startswith('pool'):
                        r=prior[i,scope,name[-1]]
                        assert h==float(r['threshold']) and all(d[k]==int(r[k]) for k in d)
                    d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                             added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum())
                    rows.append(dict(panel=i,scope=scope,pair=mode,confidence=name,t=t,h=h,**d))
    assert len(rows)==84
    save(ROOT/'local-thresholds.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
