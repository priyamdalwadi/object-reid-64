"""Test dependence on camera-relative endpoints using development objects."""
from early_mix import (np,BASE,ROOT,csv,run,combine,calibrate,audit,outcomes,save,
                       threadpool_limits,fit_arm,mix,inputs)


def center(bounds):
    h=bounds[:,1]-bounds[:,0]
    return .5+h[:,None]*np.array([-.5,.5])


def constant(bounds):
    return np.full_like(bounds,128/255)


def main():
    prior={(r['mode'],r['panel'],r['scope']):r for r in csv.DictReader(
        (BASE/'early-mix.csv').open()) if float(r['r']) in (0,.5)}
    rows=[]
    baseline={}
    fixed={}
    def inspect(i,packs):
        for j,(pack,_) in enumerate(packs):
            r=pack[-1]
            assert r.nbytes==64*140
            other=np.delete(r,[58,59],axis=1)
            if transform is None:
                fixed[i,j]=other
            assert np.array_equal(other,fixed[i,j])
            if transform is constant:
                assert (r[r.any(1),58:60]==128).all()

    def observe(i,fit,bank,large,widths):
        if transform is constant:
            for x,ok,_ in fit+[d for main,cand,query in bank for d in (main,cand,*query)]:
                assert np.max(abs(x[ok][:,[2,3,-2,-1]]))<1e-10
        heads=[]
        for rule,a in [('native',1),(np.max,2)]:
            head,kwargs=fit_arm([combine(d,rule) for d in fit],None,None,('asinh',a),{})
            heads.append((head,rule,kwargs))
        block,t,h=calibrate(mix(heads,bank))
        hit,err,_=outcomes(block,t,h)
        if transform is None:
            baseline[i]=hit,err
        ref,base=baseline[i]
        for scope,n in [('first',1),('all',140)]:
            d=audit(block[:n],'sum',t,h)
            if transform is None:
                row=prior[mode,str(i),scope]
                assert (t,h)==(float(row['t']),float(row['h']))
                assert all(int(row[k])==v for k,v in d.items())
            d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                     added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum())
            rows.append(dict(mode=mode,arm=arm,panel=i,scope=scope,t=t,h=h,**d))
        print(mode,arm,i,d['correct'],d['unknown'],flush=True)

    for mode in ['cls','6mean']:
        dino=None if mode=='cls' else inputs(mode,.5,[])
        for arm,transform in [('original',None),('center',center),('constant',constant)]:
            run(observe,dino=dino,inspect=inspect,bound_transform=transform)
    assert len(rows)==36
    save(ROOT/'position-check.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
