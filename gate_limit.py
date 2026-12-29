"""Exact retrospective ceilings for fixed two-threshold decisions."""
from fixed_transfer import main,table,scores,evaluate,np,save,ROOT,threadpool_limits


def limit(block,n,row):
    s,m,c,right,_=block
    pairs=np.sort(s[:n][m[:n]])
    top=s[:n].max(2)
    raw=top[:,:44][right[:n]]
    good=c[:n,:44][right[:n]]
    unique=np.isfinite(c[:n,44:])
    unknown=top[:,44:][unique]
    trust=c[:n,44:][unique]
    assert len(pairs)==row['pairs'] and len(raw)==row['rank']
    a,b=(len(pairs)-1)//100,(row['absent']-1)//100
    floor=np.nextafter(pairs[-1-a],np.inf)
    assert (pairs>=floor).sum()<=a
    best=0
    for t in np.unique(np.r_[floor,raw[raw>=floor],np.inf]):
        active=trust[unknown>=t]
        h=-np.inf if len(active)<=b else np.nextafter(np.sort(active)[-1-b],np.inf)
        assert (active>=h).sum()<=b
        best=max(best,int(((raw>=t)&(good>=h)).sum()))
    ceiling=(raw>=floor).sum()
    assert best<=ceiling<=row['rank']
    feasible=row['false_pairs']<=a and row['unknown']<=b
    if feasible:
        assert best>=row['correct']
    return dict(official_feasible=int(feasible),pair_ceiling=ceiling,best=best,
                required=(85*row['known']+99)//100)


if __name__=='__main__':
    with threadpool_limits(1):
        prior=[r for r in table('fixed-transfer') if r['arm']=='smooth' and r['group']!='single']
        rows=[]
        def inspect(cat,z,t,h):
            block=scores(z,0)
            for n,row in zip([1,len(block[0])],evaluate(z,t,h)):
                ref,=[r for r in prior if r['category']==cat and r['scope']==row['scope']]
                assert float(ref['t'])==t and float(ref['h'])==h
                assert all(str(v)==ref[k] for k,v in row.items())
                rows.append(dict(category=cat,**row,**limit(block,n,row)))
        main(inspect)
        assert len(rows)==len(prior)==20
        save(ROOT/'gate-limit.csv',rows)
