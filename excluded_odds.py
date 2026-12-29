"""From CameraLab after excluded_cache. Never use audit outputs as gates."""
from excluded_cache import read,grouped,CATS,ANGLES,np,table,ROOT,threadpool_limits
from gate_rectangles import curve,allocate,check,save
from gate_sweep import sweep,collect
from scipy.special import logsumexp
from collections import defaultdict


def adjust(v,w):
    s,m,c,right,probe=v
    r=np.sort(s,axis=2)
    odds=r[:,:,-1]-logsumexp(r[:,:,:-1],axis=2)+np.log(21)
    assert np.isfinite(odds).all() and odds.min()>0
    return s,m,c+w*odds,right,probe


def fit(cat,fold,rows,alternate=None):
    cb,tests=read(cat,fold)
    prior=table('category-drop')
    base={}
    for w in ([0,.5,1] if alternate is None else [0,1]):
        weight=w
        if alternate is not None and w:
            cb,tests=alternate
            weight=0
        hits,neg,raw,t,h=grouped([adjust(v,weight) for v in cb])[2]
        if not w:
            g,=[r for r in table('category-drop-audit') if r['omit']==cat and int(r['fold'])==fold]
            assert (float(g['t']),float(g['h']))==(t,h)
        for a,v in zip(ANGLES,tests):
            s,m,c,right,_=adjust(v,weight)
            ok=(s.max(2)>=t)&(c>=h)
            hit=ok[:,:44]&right
            err=ok[:,44:]
            if not w:
                base[a]=hit,err
            old,bad=base[a]
            for scope,n in [('first',1),('all',len(s))]:
                row=dict(fold=fold,category=cat,start=a,scope=scope,correct=hit[:n].sum(),
                    known=hit[:n].size,unknown=err[:n].sum(),absent=err[:n].size,
                    rank=right[:n].sum(),eligible=(right[:n]&(s.max(2)[:n,:44]>=t)).sum(),
                    wrong=(ok[:n,:44]&~right[:n]).sum(),false_pairs=((s[:n]>=t)&m[:n]).sum(),
                    pairs=m[:n].sum())
                if not w:
                    ref,=[r for r in prior if r['arm']=='excluded' and all(
                        r[k]==str(row[k]) for k in ['category','start','fold','scope'])]
                    assert all(str(val)==ref[k] for k,val in row.items())
                rows.append(dict(row,w=w,t=t,h=h,cal_hits=hits,cal_unknown=-neg,cal_pairs=-raw,
                    gained=(hit&~old)[:n].sum(),lost=(old&~hit)[:n].sum(),
                    added=(err&~bad)[:n].sum(),prevented=(~err&bad)[:n].sum()))
    print(cat,fold,'verified',flush=True)


def audit(outputs=None,prefix="excluded-odds",arms=(0,.5,1)):
    check()
    fronts=defaultdict(list)
    rows=[]
    for cat in CATS:
        for fold in range(2):
            _,tests=read(cat,fold)
            for w in arms:
                for scope,budget in [('first',16),('all',916)]:
                    blocks=[adjust(v,w) for v in tests] if outputs is None else outputs[cat,fold,w]
                    p,e,k,u=collect(blocks,scope=='first')
                    r,c,y=map(np.array,zip(*e))
                    y=y.astype(bool)
                    assert (~y).sum()==u
                    cap=(len(p)-1)//100
                    floor=np.nextafter(np.partition(p,-cap-1)[-cap-1],np.inf)
                    assert (p>=floor).sum()<=cap
                    local=curve(r,c,y,budget,floor,True)
                    relaxed=curve(r,c,y,budget,-np.inf,True)
                    assert (relaxed>=local).all()
                    lim=(u-1)//100
                    best,_=sweep(p,e,cap,lim,(85*k+99)//100)
                    assert best[0]==local[lim]
                    fronts[scope,w].append((local,relaxed))
                    rows.append(dict(scope=scope,w=w,category=cat,fold=fold,known=k,absent=u,
                        budget=lim,local=local[lim],relaxed=relaxed[lim]))
    for (scope,w),cells in fronts.items():
        k,u=[sum(r[key] for r in rows if r['scope']==scope and r['w']==w)
             for key in ('known','absent')]
        budget=(u-1)//100
        assert (k,u,budget)==((1408,1688,16) if scope=='first' else (68112,91672,916))
        local,relaxed=(allocate(v)[budget] for v in zip(*cells))
        rows.append(dict(scope=scope,w=w,category='pooled',fold='both',known=k,absent=u,
                         budget=budget,local=local,relaxed=relaxed))
        print(rows[-1],flush=True)
    save(ROOT/(prefix+'-bounds.csv'),rows)


if __name__=='__main__':
    with threadpool_limits(1):
        rows=[]
        for cat in CATS:
            for fold in range(2):
                fit(cat,fold,rows)
        assert len(rows)==192
        save(ROOT/'excluded-odds.csv',rows)
        audit()
