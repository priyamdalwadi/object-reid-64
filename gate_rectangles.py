"""Label-aware audit only. Run from CameraLab after probe_gallery."""
from probe_gallery import samples,enrich,regression,np,ROOT,table,save,threadpool_limits
from collections import defaultdict
from itertools import product


def curve(raw,conf,good,budget,floor,free):
    keep=(raw>=floor)&np.isfinite(conf)
    raw,conf,good=raw[keep],conf[keep],good[keep]
    best=np.zeros(budget+1,dtype=int)
    if not good.any():
        return best
    levels,idx=np.unique(-conf,return_inverse=True)
    counts=np.zeros((2,len(levels)),dtype=int)
    order=np.argsort(-raw)
    stops=np.r_[1+np.flatnonzero(np.diff(raw[order])),len(order)] if free else [len(order)]
    start=0
    for stop in stops:
        i=order[start:stop]
        start=stop
        np.add.at(counts,((~good[i]).astype(int),idx[i]),1)
        if good[i].any():
            yes,no=counts.cumsum(axis=1)
            # For each distinct false count only its last hit total matters.
            end=np.searchsorted(no,budget,side='right')
            if end:
                last=np.r_[np.flatnonzero(np.diff(no[:end])),end-1]
                cost=no[last]
                best[cost]=np.maximum(best[cost],yes[last])
    return np.maximum.accumulate(best)


def allocate(fronts):
    current=np.zeros_like(fronts[0])
    for a in fronts:
        result=np.zeros_like(a)
        for i in np.r_[0,1+np.flatnonzero(np.diff(a))]:
            np.maximum(result[i:],a[i]+current[:len(a)-i],out=result[i:])
        current=result
    return current


def check():
    rng=np.random.default_rng(2026)
    for trial in range(64):
        fronts,choices=[],[]
        for j in range(3):
            r,c,y=rng.integers(0,4,(3,rng.integers(0,12)))
            y=y<2
            free=bool(rng.integers(2))
            floor=rng.integers(3)
            a=curve(r,c,y,8,floor,free)
            opts=set()
            for t in range(floor,5) if free else [floor]:
                for h in range(5):
                    ok=(r>=t)&(c>=h)
                    opts.add(((ok&y).sum(),(ok&~y).sum()))
            assert all(a[b]==max(h for h,u in opts if u<=b) for b in range(9))
            choices.append(opts)
            fronts.append(a)
        counts=np.array([sum(map(np.array,z)) for z in product(*choices)])
        assert all(h==counts[counts[:,1]<=b,0].max() for b,h in enumerate(allocate(fronts)))


def gather():
    data=[]
    prior=table('probe-gallery')
    for fold,source,target,cal,panels in samples([.5],enrich):
        def select(group):
            return [(a,x,y['cyclic']) for a,x,y in group]
        maps,mu,_=regression(select(source),select(target),.1,True)
        gate,=[r for r in table('probe-gallery-audit') if r['arm']=='cyclic' and
               r['role']=='cal' and int(r['fold'])==fold]
        t,h=float(gate['t']),float(gate['h'])
        for (cat,start),((s,m,c,right,probe),x,_) in panels.items():
            n=len(s)
            idx=2*probe+np.arange(2*n)%2
            delta=(x-mu)@maps['both']
            raw=s-delta[idx,0,None]
            conf=c-delta[idx,1]
            top=raw.max(2)
            thin=x[idx,0]<np.log(.5)
            ok=(top>=t)&(conf>=h)
            good=np.zeros_like(ok)
            good[:,:44]=right
            absent=np.broadcast_to(np.arange(2*n)>=44,ok.shape)
            for scope,end in [('first',1),('all',n)]:
                r,=[r for r in prior if r['arm']=='cyclic' and int(r['fold'])==fold and
                    r['category']==cat and int(r['start'])==start and r['scope']==scope]
                counts=dict(known=44*end,absent=absent[:end].sum(),pairs=m[:end].sum(),
                    correct=(ok&good)[:end].sum(),unknown=(ok&absent)[:end].sum(),
                    false_pairs=(raw[:end][m[:end]]>=t).sum(),wrong=(ok&~good&~absent)[:end].sum())
                assert all(int(r[k])==v for k,v in counts.items())
            for flag in [0,1]:
                keep=thin==flag
                if keep.any():
                    use=keep&(good|absent)
                    data.append(((fold,cat,flag,start),t,(keep&~absent).sum(),
                                 raw[m&keep[:,:,None]],top[use],conf[use],good[use]))
    return data


def run():
    check()
    data=gather()
    rows,details=[],[]
    for depth,label in enumerate(['fold','category','thin','start'],1):
        groups=defaultdict(list)
        for key,*values in data:
            groups[key[:depth]].append(values)
        cells=[]
        for key,group in groups.items():
            f=key[0]
            fixed,=set(a[0] for a in group)
            known=sum(a[1] for a in group)
            pairs,r,c,y=[np.concatenate(v) for v in list(zip(*group))[2:]]
            absent=(~y).sum()
            cap=(len(pairs)-1)//100
            local=np.nextafter(np.partition(pairs,-cap-1)[-cap-1],np.inf)
            assert (pairs>=local).sum()<=cap
            floors=dict(fixed=fixed,local=local,relaxed=-np.inf)
            fronts={mode:curve(r,c,y,916,t,mode!='fixed') for mode,t in floors.items()}
            assert all(np.all(fronts['relaxed']>=a) for a in fronts.values())
            errors=(pairs>=fixed).sum()
            cells.append((f,known,absent,len(pairs),errors,fronts))
            lim=max(0,(absent-1)//100)
            if depth==1:
                ref,=[a for a in table('probe-gallery-audit') if a['arm']=='cyclic' and
                       a['role']=='hindsight' and int(a['fold'])==f]
                assert fronts['local'][lim]==int(ref['correct'])
            details.append(dict(level=label,fold=f,category=key[1] if depth>=2 else 'all',
                thin=key[2] if depth>=3 else 'all',start=key[3] if depth>=4 else 'all',
                known=known,absent=absent,rank=y.sum(),pairs=len(pairs),fixed_errors=errors,
                cell_budget=lim,**{mode:a[lim] for mode,a in fronts.items()}))
        for scope in [0,1,'pooled']:
            subset=[a for a in cells if scope in [a[0],'pooled']]
            known,absent,pairs,errors=np.sum([a[1:5] for a in subset],axis=0)
            budget=(absent-1)//100
            assert errors*100<pairs and budget<=916
            if scope=='pooled':
                assert (known,absent,pairs,errors)==(68112,91672,3447136,6666)
            for mode in floors:
                hits=allocate([a[-1][mode] for a in subset])[budget]
                if depth>1 and mode!='local':
                    assert hits>=rows[-9]['hits']
                rows.append(dict(level=label,scope=scope,mode=mode,cells=len(subset),
                    known=known,absent=absent,budget=budget,target=(85*known+99)//100,hits=hits))
        print(label,rows[-1],flush=True)
    save(ROOT/'gate-rectangles.csv',rows)
    save(ROOT/'gate-rectangles-cells.csv',details)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
