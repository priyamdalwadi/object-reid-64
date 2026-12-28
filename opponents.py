"""Confidence from close gallery rivals. No change to candidate ranking."""
from two_way import np,ROOT,BASE,csv,save,threadpool_limits,run,MASK,audit
from quarter_final import measurements
from calibration import floor_for
from scipy.special import logsumexp


def confidence(z,mode):
    v=np.sort(z,axis=1)[:,::-1]
    s=v[:,0]
    if mode.startswith('k'):
        k=int(mode[1:])
        r=v[:,1:k+1].mean(1)
    else:
        k=1
        temp=float(mode[1:])
        rivals=np.where(v[:,1:]>MASK,v[:,1:],-np.inf)
        r=temp*logsumexp(rivals/temp,axis=1)
    return np.where((s>v[:,1])&(v[:,k]>MASK),s+.5*(s-r),-np.inf)


def main():
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'two-way-gates.csv').open())
           if r['limit']=='24' and r['beta']=='0.5'}
    rows=[]
    def observe(i,cal,block):
        pairs=measurements([cal[:2]])[2]
        t=np.nextafter(np.sort(pairs)[-25],np.inf)
        assert len(cal[1])==236 and len(pairs)==6116 and (pairs>=t).sum()<=24
        modes=['k1','k2','k4','k8','T0.5','T1','T2','T4']
        for scope,n in [('first',1),('all',140)]:
            part=block[:n]
            sizes=[b[2] for b in part]
            a,b=map(np.vstack,zip(*(x[:2] for x in part)))
            known,unknown,p=measurements([x[:2] for x in part])
            right=known[3]
            controls=prior[scope,str(i)]
            raw=known[0]>=t
            for mode in modes:
                cf=confidence(cal[1],mode)
                h=floor_for(cf,len(cf))
                assert np.isfinite(h) and (cf>=h).sum()<=2
                accepted=raw&(confidence(a,mode)>=h)
                hit=right&accepted
                err=(unknown[0]>=t)&(confidence(b,mode)>=h)
                if mode=='k1':
                    baseline=hit,err
                    assert np.isclose(h,float(controls['h']))
                    check=audit(part,'sum',t,h)
                    assert all(int(controls[k])==v for k,v in check.items())
                d=dict(correct=hit.sum(),known=len(hit),plus=hit[::2].sum(),minus=hit[1::2].sum(),
                       rank=right.sum(),raw_hits=(raw&right).sum(),wrong=(accepted&~right).sum(),
                       unknown=err.sum(),absent=len(err),positive=err[::2].sum(),negative=err[1::2].sum(),
                       false_pairs=(p>=t).sum(),pairs=len(p),small=sum(j<22 for j in sizes),
                       gained=(hit&~baseline[0]).sum(),lost=(baseline[0]&~hit).sum(),
                       added=(err&~baseline[1]).sum(),removed=(baseline[1]&~err).sum())
                for key in d:
                    if key in controls and (mode=='k1' or key in ['rank','false_pairs','pairs']):
                        assert d[key]==int(controls[key])
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
    run(observe)
    for mode in dict.fromkeys(r['mode'] for r in rows):
        for scope in ['first','all']:
            group=[r for r in rows if (r['mode'],r['scope'])==(mode,scope)]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['wrong'],d['raw_hits'],d['small'])
    save(ROOT/'opponents.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
