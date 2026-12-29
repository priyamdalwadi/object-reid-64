"""Build training-only agreement samples with independent inner maps."""
from levels import np,fit,check
from coarse_codec import divisors


def gather(ref,raw,cache,variants,other,panel):
    from candidate import build,frames,estimate
    out=[]
    stats=[]
    blocks=np.split(other,4)
    assert np.array_equal(np.concatenate(blocks),other)
    for fold,block in enumerate(blocks):
        train=np.setdiff1d(other,block)
        assert len(train) in [72,96] and not np.intersect1d(train,block).size
        mapping=estimate(ref,[(v,cache) for v in variants],train,panel,fold,stats)['discriminant']
        # The agreement bytes precede projection coding and do not depend on it.
        out.append(build(ref,raw,frames(block),cache,mapping,None)[-1])
    result=np.vstack(out)
    assert len(stats)==8 and min(s['rank'] for s in stats)>=64
    assert np.array_equal(result.any(1),cache['valid'][frames(other)].reshape(-1,4)[:,::2].all(1))
    return result,min(s['rank'] for s in stats)


def learn(key,records,rank,logs):
    levels=fit(records)
    x=divisors(records[records.any(1),56:58])
    for j,k in enumerate(['dino','siglip']):
        v=x[:,j]
        logs.append(dict(method=key[0],panel=key[1],pool=len(key[2]),branch=k,
                         min_inner_rank=rank,n=len(v),floor=(v==.5).sum(),
                         mean=v.mean(),sd=v.std(),minimum=v.min(),maximum=v.max()))
    return levels


if __name__=='__main__':
    from breadth import run,threadpool_limits
    check()
    with threadpool_limits(1):
        run(coarse=True,learned=True,nested=True)
