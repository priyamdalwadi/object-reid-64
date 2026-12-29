"""Development diagnostic only, using excluded_cache scores."""
from excluded_odds import read,CATS,np,ROOT,save,check,allocate,curve,collect,threadpool_limits


def compute(scope,k,u,control):
    budget=(u-1)//100
    target=(85*k+99)//100
    cells=[]
    for i,cat in enumerate(CATS):
        for fold in range(2):
            _,tests=read(cat,fold)
            p,e,n,m=collect(tests,scope=='first')
            s,c,y=map(np.array,zip(*e))
            y=y.astype(bool)
            assert m==(~y).sum()
            cap=(len(p)-1)//100
            floor=np.nextafter(np.partition(p,-cap-1)[-cap-1],np.inf)
            assert (p>=floor).sum()<=cap
            a=(y&(s>=floor)).sum()
            local=curve(s,c,y,budget,floor,True)
            relaxed=curve(s,c,y,budget,-np.inf,True)
            assert (local<=relaxed).all() and local.max()<=a<=y.sum()<=n
            cells.append((1<<i,n,m,a,local,relaxed))
            details.append(dict(scope=scope,category=cat,fold=fold,known=n,absent=m,rank=y.sum(),
                              raw_eligible=a,nonmates=len(p),passed=(p>=floor).sum(),cap=cap))
    assert sum(v[1] for v in cells)==k and sum(v[2] for v in cells)==u
    rows=[]
    for mask in range(16):
        chosen=[v for v in cells if v[0]&mask]
        others=[v for v in cells if not v[0]&mask]
        name='+'.join(c for i,c in enumerate(CATS) if mask&(1<<i)) or 'none'
        def best(index):
            return allocate([v[index] for v in others])[budget] if others else 0
        lo,hi=best(4),best(5)
        assert lo<=hi
        if not mask:
            assert lo==hi==control
        for mode,j in [('verifier',3),('replacement',1)]:
            perfect=sum(v[j] for v in chosen)
            assert 0<=perfect+lo<=perfect+hi<=k
            rows.append(dict(scope=scope,mode=mode,mask=mask,changed=name,known=k,
                        absent=u,budget=budget,target=target,oracle_hits=perfect,
                        local=perfect+lo,relaxed=perfect+hi))
    for v in rows:
        for key in ('local','relaxed'):
            v[key+'_minimal']=int(v[key]>=target and not any(
                r['mode']==v['mode'] and r['mask']!=v['mask'] and
                r['mask']&v['mask']==r['mask'] and r[key]>=target for r in rows))
    return rows


if __name__=='__main__':
    details=[]
    with threadpool_limits(1):
        check()
        rows=compute('first',1408,1688,1177)+compute('all',68112,91672,52885)
        save(ROOT/'category-oracle.csv',rows)
        save(ROOT/'category-oracle-cells.csv',details)
        for r in rows:
            if r['local_minimal'] or r['relaxed_minimal'] or (r['mode']=='replacement' and r['mask']==13):
                print(r['scope'],r['mode'],r['changed'],r['local'],r['relaxed'],
                      r['local_minimal'],r['relaxed_minimal'])
