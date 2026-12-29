"""From CameraLab after aspect_byte."""
from aspect_byte import evaluate,gs,np,save,ROOT,table,threadpool_limits
from bisect import bisect_left,bisect_right,insort
from collections import Counter
from itertools import groupby


def grouped(cb):
    p,_,_,_=gs.collect(cb)
    p=np.sort(-p)
    events=[]
    for j,(s,m,c,right,probe) in enumerate(cb):
        assert np.isfinite(c).all()
        r=s.max(2)
        events.extend(zip(r[:,:44][right],c[:,:44][right],[-1]*int(right.sum())))
        events.extend(zip(r[:,44:].ravel(),c[:,44:].ravel(),40*(j%6)+probe[:,44:].ravel()))
    assert set(Counter(i for _,_,i in events if i>=0).values())=={144}
    best={k:(0,0,0,np.inf,np.inf) for k in [1,2,3]}
    good,bad=[],[]
    peaks={}
    for t,group in groupby(sorted(events,reverse=True),key=lambda e:e[0]):
        cost=bisect_right(p,-t)
        if cost>8236:
            break
        for _,v,i in group:
            if i<0:
                insort(good,-v)
            else:
                insort(bad,-v)
                peaks[i]=min(peaks.get(i,np.inf),-v)
        order=sorted(peaks.values())
        for k in best:
            hits=bisect_left(good,order[k]) if k<len(order) else len(good)
            if hits:
                h=-good[hits-1]
                best[k]=max(best[k],(hits,-bisect_right(bad,-h),-cost,t,h))
    assert best[1][0]<=best[2][0]<=best[3][0]
    return best


def count(views,t,h):
    ids=Counter()
    correct=pairs=0
    for key,(s,m,c,right,probe) in views:
        ok=(s.max(2)>=t)&(c>=h)
        correct+=(ok[:,:44]&right).sum()
        pairs+=(s[m]>=t).sum()
        ids.update((key,int(i)) for i in probe[:,44:][ok[:,44:]])
    return correct,sum(ids.values()),pairs,len(ids),max(ids.values(),default=0)


def observe(fold,arm,cb,tests):
    gs.observe(fold,arm,cb,tests,4,2000)
    base,oracle=gs.audit[-2:]
    gates=[(0,base)]
    for limit,(hits,neg,raw,t,h) in grouped(cb).items():
        g=dict(base,arm=arm+'_id'+str(limit),correct=hits,unknown=-neg,false_pairs=-raw,
               t=t,h=h,budget='',least_unknown='')
        gates.append((limit,g))
        gs.audit.extend([g,dict(oracle,arm=g['arm'])])
    prior={}
    for limit,g in gates:
        t,h=g['t'],g['h']
        a=count(((j%6,v) for j,v in enumerate(cb)),t,h)
        assert a[:3]==(g['correct'],g['unknown'],g['false_pairs']) and a[2]<=8236
        assert a[3]<=limit if limit else a[1]<=17
        b=count(((k[0],v) for k,v in tests.items()),t,h)
        g.update(id_limit=limit or '',cal_ids=a[3],cal_max=a[4],test_ids=b[3],test_max=b[4])
        for k,(s,m,c,right,probe) in tests.items():
            ok=(s.max(2)>=t)&(c>=h)
            hit=ok[:,:44]&right
            err=ok[:,44:]
            if not limit:
                prior[k]=hit,err
            old,bad=prior[k]
            info=dict(fold=fold,arm=g['arm'],category=k[0],start=k[1])
            logs.append(dict(**info,correct=hit.sum(),unknown=err.sum(),gained=(hit&~old).sum(),
                lost=(~hit&old).sum(),added=(err&~bad).sum(),prevented=(~err&bad).sum()))
            if limit:
                for scope,n in [('first',1),('all',len(s))]:
                    gs.rows.append(dict(**info,scope=scope,correct=hit[:n].sum(),known=hit[:n].size,
                        unknown=err[:n].sum(),absent=err[:n].size,wrong=(ok[:n,:44]&~right[:n]).sum(),
                        false_pairs=(s[:n][m[:n]]>=t).sum(),pairs=m[:n].sum()))
        rows=[r for r in gs.rows if r['fold']==fold and r['arm']==g['arm'] and r['scope']=='all']
        assert tuple(sum(r[k] for r in rows) for k in ['correct','unknown','false_pairs'])==b[:3]
    for g in gs.audit:
        if g['role']=='hindsight':
            g.update(id_limit='',cal_ids='',cal_max='',test_ids='',test_max='')


if __name__=='__main__':
    gs.rows,gs.audit,logs=[],[],[]
    with threadpool_limits(1):
        evaluate(True,[],{},observe)
    for arm in ['rank_add','margin_add']:
        old=[r for r in table('aspect-byte') if r['arm']==arm]
        new=[r for r in gs.rows if r['arm']==arm]
        assert len(old)==len(new)==64
        assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==512 and len(gs.audit)==32
    save(ROOT/'identity-budget.csv',gs.rows)
    save(ROOT/'identity-budget-audit.csv',gs.audit)
    save(ROOT/'identity-budget-paired.csv',logs)
