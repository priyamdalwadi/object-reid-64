"""Retrospective only. Run from CameraLab after visibility."""
from kiss_metric import run,np,table,evaluate,scores,ROOT,save,threadpool_limits
from itertools import product


def options(conf,good):
    # Include reject-all and every whole tied score level.
    _,idx=np.unique(-conf,return_inverse=True)
    hit=np.r_[0,np.cumsum(np.bincount(idx[good]))]
    bad=np.r_[0,np.cumsum(np.bincount(idx[~good]))]
    size=idx.max()+2 if len(conf) else 1
    return np.column_stack([np.pad(a,(0,size-len(a)),mode='edge') for a in [hit,bad]])


def solve(blocks,target,budget):
    maximum=sum(a[-1,0] for a in blocks)
    slack=maximum-target
    cost=np.zeros(max(0,slack)+1,dtype=int)
    hits=np.zeros(budget+1,dtype=int)
    for a in blocks:
        # At most this many lost hits or false accepts. Only Pareto improvements matter.
        new=np.full_like(cost,10**9)
        best=np.zeros_like(hits)
        for h,b in a:
            lost=a[-1,0]-h
            if lost<=slack:
                np.minimum(new[lost:],cost[:len(cost)-lost]+b,out=new[lost:])
            if b<=budget:
                np.maximum(best[b:],hits[:len(hits)-b]+h,out=best[b:])
            if b>budget and lost==0:
                break
        cost,hits=new,best
    return int(cost[-1]) if slack>=0 else -1,int(hits[-1])


def check():
    rng=np.random.default_rng(79)
    for _ in range(64):
        blocks=[]
        for j in range(3):
            n=rng.integers(0,7)
            c=rng.integers(0,4,n)
            y=rng.random(n)<.5
            a=options(c,y)
            assert set(map(tuple,a))=={((y&(c>=t)).sum(),(~y&(c>=t)).sum()) for t in range(5)}
            blocks.append(a)
        h,b=np.array([sum(p) for p in product(*blocks)]).T
        for t in range(h.max()+2):
            lim=rng.integers(0,12)
            assert solve(blocks,t,lim)==(b[h>=t].min() if t<=h.max() else -1,h[b<=lim].max())


def main():
    check()
    prior=[r for r in table('kiss-metric') if r['arm']=='assisted_full' and r['group']=='extra']
    wider=[r for r in table('visibility') if r['arm']=='full2' and r['limit']=='1441'
           and r['group']=='extra' and r['scope']=='all']
    raw,={float(r['t']) for r in wider}
    values=[]
    pairs=[]
    offset=0
    def collect(arm,group,cat,angle,z,t,h):
        nonlocal offset
        if arm!='assisted_full' or group!='extra':
            return
        for row in evaluate(z,t,h):
            ref,=[r for r in prior if r['category']==cat and int(r['start'])==angle and r['scope']==row['scope']]
            assert all(str(v)==ref[k] for k,v in row.items())
        s,m,c,right,probe=scores(z,0)
        ref,=[r for r in wider if r['category']==cat and int(r['start'])==angle]
        assert (s[m]>=raw).sum()==int(ref['false_pairs'])
        assert ((s[:,:44].max(2)>=raw)&right).sum()==int(ref['eligible'])
        pairs.append(s[m])
        n=len(s)
        winner=(s.argmax(2)+np.arange(n)[:,None])%n+offset
        good=np.zeros_like(c,bool)
        good[:,:44]=right
        absent=np.zeros_like(good)
        absent[:,44:]=True
        assert np.all(winner[good]==probe[good]+offset)
        values.append((s.max(2).ravel(),c.ravel(),good.ravel(),absent.ravel(),
                       winner.ravel(),winner.ravel()*4+angle//45))
        if angle==135:
            offset+=n
    run(collect)
    top,c,good,absent,identity,view=map(np.concatenate,zip(*values))
    p=np.concatenate(pairs)
    known=(~absent).sum()
    target=(known*85+99)//100
    budget=(absent.sum()-1)//100
    assert (offset,len(values),known,good.sum(),target,budget,len(p))==(387,16,68112,66046,57896,2514,6961856)
    floor=np.nextafter(np.sort(p)[-1-(len(p)-1)//100],np.inf)
    rows,veto=[],[]
    for label,t in [('calibration',raw),('hindsight',floor)]:
        eligible=(top>=t)&np.isfinite(c)
        hits=eligible&good
        assert (p>=t).sum()*100<len(p)
        assert hits.sum()==(58087 if label=='calibration' else 60521)
        active=eligible&(good|absent)
        prev=None
        for mode,groups in [('shared',np.zeros_like(identity)),('object',identity),('view',view)]:
            order=np.flatnonzero(active)
            order=order[np.argsort(groups[order],kind='stable')]
            blocks=[options(c[ix],good[ix]) for ix in np.split(order,1+np.flatnonzero(np.diff(groups[order])))]
            minimum,best=solve(blocks,target,budget)
            assert (minimum<=budget)==(best>=target)
            if prev:
                assert minimum<=prev[0] and best>=prev[1]
            prev=minimum,best
            print(label,mode,minimum,best,flush=True)
            rows.append(dict(floor=label,mode=mode,eligible=hits.sum(),known=known,required=target,
                      budget=budget,absent=absent.sum(),false_pairs=(p>=t).sum(),pairs=len(p),
                      minimum_unknown=minimum,maximum_correct=best))
        cut=np.sort(c[hits])[-target]
        accepted=eligible&(c>=cut)
        errors=np.bincount(identity[accepted&absent],minlength=387)
        true=np.bincount(identity[accepted&good],minlength=387)
        assert errors.sum()==rows[-3]['minimum_unknown'] and true.sum()>=target
        ids=np.argsort(-errors,kind='stable')
        remaining=errors.sum()-np.r_[0,np.cumsum(errors[ids])]
        losses=np.r_[0,np.cumsum(true[ids])]
        k=np.flatnonzero(remaining<=budget)[0]
        for i in sorted({0,1,3,5,10,20,50,k}):
            veto.append(dict(floor=label,protected=i,required=k,offending_ids=(errors>0).sum(),
                      unknown=remaining[i],perfect_hits=true.sum(),blocked_hits=true.sum()-losses[i],
                      wrong_known=(accepted&~absent&~good).sum()))
    save(ROOT/'template-veto.csv',veto)
    save(ROOT/'template-limits.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
