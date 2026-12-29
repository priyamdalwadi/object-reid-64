"""Label-aware diagnostics only. From CameraLab after dual_gate."""
from dual_gate import run,table,save,ROOT,np,threadpool_limits
from monotone_bound import check,closure,P,Q
from collections import defaultdict


def main(fine=False):
    from monotone_bound import P as coarse
    P=np.union1d(coarse,np.arange(32,129,4)) if fine else coarse
    check(P)
    raw=[r for r in table('dual-gate') if r['arm']=='scaled_score']
    events={}
    def collect(fold,cat,angle,block,high,t,h):
        s,m,c,right,probe=block
        n=len(s)
        winner=(s.argmax(2)+np.arange(n)[:,None])%n
        assert np.array_equal(right,(winner[:,:44]==probe[:,:44])&np.isfinite(c[:,:44]))
        good=np.pad(right,((0,0),(0,2*n-44)))
        absent=np.broadcast_to(np.arange(2*n)>=44,c.shape)
        passed=s.max(2)>=t
        accept=passed&(c>=h)
        for scope,k in [('first',1),('all',n)]:
            r,=[r for r in raw if int(r['fold'])==fold and r['category']==cat and
                int(r['start'])==angle and r['scope']==scope]
            counts=dict(known=right[:k].size,absent=absent[:k].sum(),rank=right[:k].sum(),
                        correct=(good[:k]&accept[:k]).sum(),unknown=(absent[:k]&accept[:k]).sum(),
                        pairs=m[:k].sum(),false_pairs=(s[:k][m[:k]]>=t).sum(),
                        eligible=(good[:k]&passed[:k]).sum())
            assert all(str(v)==r[key] for key,v in counts.items())
            assert float(r['h'])==h and float(r['t'])==t
        for flag in [0,1]:
            ix=high[winner]==flag
            events[fold,cat,flag,angle]=tuple(a[ix] for a in [c,good,absent,s.max(2)])
    run(collect)
    assert len(events)==64
    rows=[]
    prior=table('category-limit')
    prev={}
    for depth,level in enumerate(['fold','category','disagreement','start'],1):
        groups=defaultdict(list)
        for k,v in events.items():
            groups[k[:depth]].append(v)
        totals={0:np.zeros_like(P),1:np.zeros_like(P)}
        for key,items in groups.items():
            c,y,u,top=map(np.concatenate,zip(*items))
            keep=np.isfinite(c)&(y|u)
            values=closure(c[keep],top[keep],y[keep],P)
            assert values[0]==Q*y.sum() and values.min()>=0
            totals[key[0]]+=values
        totals['pooled']=totals[0]+totals[1]
        for scope,utility in totals.items():
            ref=[r for r in prior if r['scope']==str(scope) and r['level']==level]
            assert len(ref)==3
            known,absent,target=[int(ref[0][k]) for k in ['known','absent','target']]
            budget=(absent-1)//100
            assert budget==int(ref[0]['budget'])
            low=max(int(r['max_hits']) for r in ref if r['mode']!='privileged')
            adjusted=utility+P*budget
            bound=int(adjusted.min()//Q)
            assert (utility>=prev.get(scope,0)).all() and low<=bound<=utility[0]//Q<=known
            prev[scope]=utility
            rows.append(dict(level=level,scope=scope,known=known,absent=absent,budget=budget,
                target=target,threshold_hits=low,upper=bound,penalty_numerator=P[adjusted.argmin()],
                **{'p'+str(p):val for p,val in zip(P,utility)}))
            print(level,scope,low,bound,flush=True)
    if fine:
        archived=table('category-surface')
        assert len(archived)==len(rows)
        for old,row in zip(archived,rows):
            assert all(old[k]==str(row[k]) for k in old if k not in ['upper','penalty_numerator'])
            assert int(old['upper'])>=row['upper']
    save(ROOT/('category-fine.csv' if fine else 'category-surface.csv'),rows)


if __name__=='__main__':
    with threadpool_limits(1):
        import sys
        main('--fine' in sys.argv)
