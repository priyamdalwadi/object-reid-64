"""From CameraLab after query_margin. Exact empirical two-cutoff sweep."""
from bisect import bisect_left,bisect_right,insort
from itertools import groupby
from query_margin import run,np,save,ROOT,table,threadpool_limits


def sweep(pairs,events,cap,budget,target,check=False):
    # A nonempty optimal rectangle can be tightened to its last true hit on
    # each axis. Enter each equal raw score atomically. At a fixed raw cutoff,
    # the first forbidden unfamiliar confidence excludes its entire tie.
    p=np.sort(-pairs)
    best=(0,0,0,np.inf,np.inf)
    minimum=np.inf
    good,bad=[],[]
    for t,group in groupby(sorted(events,reverse=True),key=lambda e:e[0]):
        cost=bisect_right(p,-t)
        if cost>cap:
            break
        for _,c,y in group:
            insort(good if y else bad,-c)
        if len(good)>=target:
            minimum=min(minimum,bisect_right(bad,good[target-1]))
        hits=bisect_left(good,bad[budget]) if len(bad)>budget else len(good)
        if hits:
            h=-good[hits-1]
            best=max(best,(hits,-bisect_right(bad,-h),-cost,t,h))
    if check:
        brute=(0,0,0,np.inf,np.inf)
        least=np.inf
        for t,_,_ in events:
            cost=int((pairs>=t).sum())
            if cost>cap:
                continue
            for _,h,_ in events:
                accepted=[y for a,b,y in events if a>=t and b>=h]
                hits=sum(accepted)
                unknown=len(accepted)-hits
                if hits>=target:
                    least=min(least,unknown)
                if unknown<=budget:
                    brute=max(brute,(hits,-unknown,-cost,t,h))
        assert best==brute and least==minimum
    return best,minimum


def collect(blocks,first=False):
    p,events=[],[]
    known=absent=0
    for s,m,c,right,_ in blocks:
        n=1 if first else len(s)
        p.append(s[:n][m[:n]])
        a=s[:n].max(2)
        known+=n*44
        absent+=n*(a.shape[1]-44)
        for sl,mask,y in [(slice(44),right[:n],1),(slice(44,None),np.isfinite(c[:n,44:]),0)]:
            events.extend(zip(a[:,sl][mask],c[:n,sl][mask],[y]*int(mask.sum())))
    return np.concatenate(p),events,known,absent


def observe(fold,arm,cal,test,starts=1,divisor=500):
    def optimize(blocks,role):
        p,e,k,u=collect(blocks)
        if role=='cal':
            cap,budget=len(p)//200,u//divisor
            assert (len(p),u,cap,budget)==(411840*starts,8640*starts,411840*starts//200,8640*starts//divisor)
        else:
            cap,budget=(len(p)-1)//100,(u-1)//100
        target=(85*k+99)//100
        (hits,neg,raw,t,h),least=sweep(p,e,cap,budget,target)
        assert hits==sum(y for a,b,y in e if a>=t and b>=h)
        assert -neg==sum(1-y for a,b,y in e if a>=t and b>=h)
        assert -raw==(p>=t).sum()<=cap and -neg<=budget
        assert (hits>=target)==(least<=budget)
        audit.append(dict(fold=fold,arm=arm,role=role,known=k,absent=u,pairs=len(p),cap=cap,
            budget=budget,correct=hits,unknown=-neg,false_pairs=-raw,target=target,
            least_unknown=least,t=t,h=h))
        return t,h
    t,h=optimize(cal,'cal')
    for (cat,start),(s,m,c,right,_) in test.items():
        accept=(s.max(2)>=t)&(c>=h)
        for scope,n in [('first',1),('all',len(s))]:
            hits=accept[:n,:44]&right[:n]
            err=accept[:n,44:]
            rows.append(dict(fold=fold,arm=arm,category=cat,start=start,scope=scope,
                correct=hits.sum(),known=hits.size,unknown=err.sum(),absent=err.size,
                wrong=(accept[:n,:44]&~right[:n]).sum(),false_pairs=(s[:n][m[:n]]>=t).sum(),
                pairs=m[:n].sum()))
    optimize(test.values(),'hindsight')


if __name__=='__main__':
    rng=np.random.default_rng(2026)
    for _ in range(200):
        events=[tuple(map(int,a)) for a in rng.integers([5,5,2],size=(12,3))]
        sweep(rng.integers(5,size=15),events,int(rng.integers(16)),int(rng.integers(6)),
              int(rng.integers(1,8)),True)
    rows,audit=[],[]
    with threadpool_limits(1):
        run(observe)
    import csv
    with (ROOT/'query-margin.csv').open() as f:
        assert list(csv.DictReader(f))==table('query-margin')
    assert len(rows)==256 and len(audit)==16
    save(ROOT/'gate-sweep.csv',rows)
    save(ROOT/'gate-sweep-audit.csv',audit)
