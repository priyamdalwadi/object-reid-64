"""Retrospective upper bounds. Does not select a decision rule."""
from band_grad import (split,coverage,read,subset,encoder,rotate,datasets,table,ANGLES,
                       attach,ROOT,np,StandardScaler,scores,fit,evaluate,save,threadpool_limits)
P=np.array([0]+[2**j for j in range(13)],dtype=np.int64)
Q=16


def closure(top,gap,hit,P=P):
    # Only boundaries at unfamiliar gaps matter. Expanding acceptance
    # within each interval adds zero or more hits at no additional cost.
    margins=np.unique(gap[~hit])
    dp=np.zeros((len(P),len(margins)+1),dtype=np.int64)
    if len(hit)==0:
        return dp[:,0]
    assert len(hit)*int(max(P))<2**60
    # k rejected margin levels. Accept iff k <= number strictly below.
    last=np.searchsorted(margins,gap,side='left')
    order=np.lexsort((last,top))
    starts=np.r_[0,1+np.flatnonzero(np.diff(top[order]))]
    for lo,hi in zip(starts,np.r_[starts[1:],len(order)]):
        ix=order[lo:hi]
        ix=ix[::-1]
        j=last[ix]
        offsets=np.r_[0,1+np.flatnonzero(np.diff(j))]
        good=np.add.reduceat(hit[ix].astype(np.int64),offsets)
        bad=np.diff(np.r_[offsets,len(ix)])-good
        cumulative=np.cumsum(Q*good[None,:]-P[:,None]*bad[None,:],axis=1)
        ends=j[offsets]+1
        for a,b,delta in zip(np.r_[ends[1:],0],ends,cumulative.T):
            dp[:,a:b]+=delta[:,None]
        rev=dp[:,::-1]
        np.maximum.accumulate(rev,axis=1,out=rev)
    return dp[:,0]


def check(P=P):
    rng=np.random.default_rng(2026)
    for n in range(10):
        for _ in range(12):
            t,g=rng.integers(0,4,(2,n))
            y=rng.random(n)<.5
            force=(t[:,None]<=t)&(g[:,None]<=g)
            masks=(np.arange(2**n)[:,None]>>np.arange(n))%2
            ok=~((masks@force>0)&(masks==0)).any(1)
            opt=(masks[ok]@(Q*y[:,None]-(~y[:,None])*P)).max(0)
            assert np.array_equal(opt,closure(t,g,y,P))


def events(z,t,h):
    s,m,c,right,_=scores(z,0)
    best=np.sort(s,axis=2)
    top=best[:,:,-1]
    gap=top-best[:,:,-2]
    accept=(top>=t)&(c>=h)
    y=np.zeros_like(top,bool)
    y[:,:44]=right
    unknown=np.zeros_like(y)
    unknown[:,44:]=True
    eligible=(y|unknown)&(gap>0)
    return (s[m],top[eligible],gap[eligible],y[eligible],
            np.array([right.size,unknown.sum(),(y&accept).sum(),(unknown&accept).sum(),(s[m]>=t).sum()]))


def bound(arm,group,blocks):
    cols=list(zip(*blocks))
    pairs,top,gap,hit=map(np.concatenate,cols[:4])
    known,absent,correct,unknown,fp=np.sum(cols[4],axis=0)
    a,b=(len(pairs)-1)//100,(absent-1)//100
    floor=np.nextafter(np.sort(pairs)[-a-1],np.inf)
    valid=top>=floor
    assert (pairs>=floor).sum()<=a
    utility=closure(top[valid],gap[valid],hit[valid])
    caps=(utility+P*b)//Q
    raw=hit[valid].sum()
    upper=caps.min()
    assert raw==caps[0] and 0<=upper<=raw<=hit.sum()<=known
    if unknown<=b and fp<=a:
        assert upper>=correct
    print(arm,group,correct,raw,upper,known,flush=True)
    return dict(arm=arm,group=group,known=known,absent=absent,pairs=len(pairs),correct=correct,
                unknown=unknown,fp=fp,rank=hit.sum(),raw=raw,upper=upper,required=(85*known+99)//100,
                **{'p'+str(p):v for p,v in zip(P,caps)})


def main():
    check()
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    fields=np.load(ROOT/'band-grad.npy')
    old=attach(read('opposite'),fields[:2928])
    train=subset(old,(4*order[:,:40].reshape(-1,1)+np.arange(4)).ravel())
    base=encoder(train)
    oblique=attach(read('azimuth'),fields[4476:])
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    test={}
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            d=attach(d,fields[2928+ix])
            for angle in ANGLES:
                test[cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    rows=[]
    for arm in ('base','relative'):
        def inputs(d):
            lab=d['lab'][:,:16].copy()
            if arm=='relative':
                lab[:,3::4]=d['lab'][:,24:28]
            return base(dict(d,lab=lab))
        x=inputs(train)
        scale=StandardScaler().fit(x.reshape(-1,15))
        def design(v):
            return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'smooth',None)
        prior=[r for r in table('band-grad') if r['group']=='extra' and r['arm']==arm]
        (t,h),={(float(r['t']),float(r['h'])) for r in prior}
        blocks={}
        for (cat,angle),d in test.items():
            z=design(inputs(d))@w
            for row in evaluate(z,t,h):
                ref,=[r for r in prior if r['category']==cat and int(r['start'])==angle and r['scope']==row['scope']]
                assert all(str(v)==ref[k] for k,v in row.items())
            blocks[cat,angle]=events(z,t,h)
        rows.append(bound(arm,'pooled',list(blocks.values())))
        for cat in clean:
            rows.append(bound(arm,cat,[blocks[cat,a] for a in ANGLES]))
        for a in ANGLES:
            rows.append(bound(arm,str(a),[blocks[cat,a] for cat in clean]))
    save(ROOT/'monotone-bound.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
