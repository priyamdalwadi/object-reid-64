"""Retrospective maximum closure bounds for fixed lag matchers."""
from lag_profile import run,table,evaluate,np,save,ROOT,threadpool_limits
from monotone_bound import events,bound,closure,P,Q,check


def pooled_test():
    rng=np.random.default_rng(42)
    for n in range(1,10):
        for _ in range(10):
            group,t,g=rng.integers(0,3,(3,n))
            y=rng.random(n)<.5
            force=(group[:,None]==group)&(t[:,None]<=t)&(g[:,None]<=g)
            masks=(np.arange(2**n)[:,None]>>np.arange(n))%2
            ok=~((masks@force>0)&(masks==0)).any(1)
            h=masks[ok]@y
            e=masks[ok]@(~y)
            u=sum(closure(t[group==j],g[group==j],y[group==j]) for j in range(3))
            assert np.array_equal(u,(Q*h[:,None]-P*e[:,None]).max(0))
            for budget in range(n+1):
                assert ((u+budget*P)//Q).min()>=h[e<=budget].max()


def main():
    check()
    pooled_test()
    panels={'local':{},'contrast':{}}
    prior=table('lag-profile')
    def collect(arm,key,z,t,h):
        group,cat,a=key
        if arm not in panels or group!='extra':
            return
        for row in evaluate(z,t,h):
            ref,=[r for r in prior if r['arm']==arm and r['category']==cat and
                  int(r['start'])==a and r['scope']==row['scope']]
            assert float(ref['t'])==t and float(ref['h'])==h
            assert all(str(v)==ref[k] for k,v in row.items())
        panels[arm][cat,a]=events(z,t,h)
    run(collect)
    rows=[]
    cells=[]
    for arm,data in panels.items():
        assert len(data)==16
        shared=bound(arm,'shared',list(data.values()))
        assert shared['known']==68112 and shared['absent']==251432 and shared['pairs']==6961856
        budget=(shared['absent']-1)//100
        assert budget==2514
        utility=np.zeros_like(P)
        for (cat,a),(_,top,gap,hit,counts) in data.items():
            u=closure(top,gap,hit)
            assert u[0]==Q*hit.sum() and (u>=0).all()
            cells.append(dict(arm=arm,category=cat,start=a,known=counts[0],absent=counts[1],
                         rank=hit.sum(),**{'u'+str(p):v for p,v in zip(P,u)}))
            utility+=u
        caps=(utility+budget*P)//Q
        assert caps[0]==shared['rank']
        assert all(v>=shared['p'+str(p)] for p,v in zip(P,caps))
        loose=dict(shared,group='category_start_no_pair_limit',raw=shared['rank'],
                   upper=caps.min(),**{'p'+str(p):v for p,v in zip(P,caps)})
        rows.extend([shared,loose])
        print(arm,'relaxed',caps.min(),flush=True)
    save(ROOT/'lag-bound.csv',rows)
    save(ROOT/'lag-utilities.csv',cells)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
