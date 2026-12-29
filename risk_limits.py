"""Run from CameraLab after panel_risk. No thresholds exported."""
from panel_risk import run,table,evaluate,np,save,ROOT,threadpool_limits
from monotone_bound import events,bound,closure,P,Q,check
from lag_bound import pooled_test
from itertools import product

D=1024
L=np.r_[0,np.rint(2**np.arange(0,19,.125)).astype(np.int64)]


def raw_util(good,bad):
    a=np.sort(good)
    b=np.sort(bad)
    cut=np.unique(a)
    h=np.r_[0,len(a)-np.searchsorted(a,cut)]
    f=np.r_[0,len(b)-np.searchsorted(b,cut)]
    return (D*h[:,None]-L*f[:,None]).max(0)


def test_raw():
    rng=np.random.default_rng(9)
    for _ in range(30):
        data=[(rng.integers(4,size=rng.integers(7)),rng.integers(4,size=6)) for i in range(3)]
        u=sum(raw_util(*d) for d in data)
        hf=np.array([[sum((d[j]>=t).sum() for d,t in zip(data,ts)) for j in range(2)]
                     for ts in product(range(5),repeat=3)])
        h,f=hf.T
        assert np.array_equal(u,(D*h[:,None]-L*f[:,None]).max(0))
        for b in range(19):
            assert ((u+b*L)//D).min()>=h[f<=b].max()


def audit(arm,group,data):
    a=bound(arm,group,data)
    budget=(a['pairs']-1)//100
    b=(a['absent']-1)//100
    u=np.zeros_like(L)
    v=np.zeros_like(P)
    conf=[]
    labels=[]
    for pairs,top,gap,hit,counts in data:
        u+=raw_util(top[hit],pairs)
        v+=closure(top,gap,hit)
        conf.append(top+.5*gap)
        labels.append(hit)
    c,y=np.concatenate(conf),np.concatenate(labels)
    threshold=np.sort(c[~y])[-1-b]
    assert ((c>threshold)&~y).sum()<=b
    independent=((c>threshold)&y).sum()
    raw_cap=((u+L*budget)//D).min()
    gap_cap=((v+P*b)//Q).min()
    assert a['raw']<=raw_cap<=a['rank']
    assert max(a['upper'],independent)<=gap_cap<=a['rank']
    if a['unknown']<=b:
        assert gap_cap>=a['correct']
    if a['fp']<=budget:
        assert a['raw']>=a['correct']
    return dict(arm=arm,group=group,confidence=independent,cell_raw=raw_cap,
                cell_monotone=gap_cap,**{k:t for k,t in a.items() if k not in ('arm','group')})


def main():
    check()
    pooled_test()
    test_raw()
    data={}
    prior=table('panel-risk')
    def collect(arm,group,cat,angle,z,t,h):
        for row in evaluate(z,t,h):
            ref,=[r for r in prior if r['arm']==arm and r['category']==cat and r['group']==group
                  and int(r['start'])==angle and r['scope']==row['scope']]
            assert float(ref['t'])==t and float(ref['h'])==h
            assert all(str(v)==ref[k] for k,v in row.items())
        data.setdefault((arm,group),[]).append(events(z,t,h))
    run(collect)
    assert len(data)==6 and sum(map(len,data.values()))==66
    rows=[audit(*k,d) for k,d in data.items()]
    save(ROOT/'risk-limits.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
