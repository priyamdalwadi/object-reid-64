"""Optimal 1-D squared-error partitions for the agreement factors."""
from itertools import combinations
import numpy as np


def centers(x):
    values,weights=np.unique(x,return_counts=True)
    n=len(values)
    assert n>0
    if n<=4:
        return np.pad(values,(0,4-n),mode='edge').astype('f')
    def sums(a):
        c=np.r_[0.,np.cumsum(a)]
        return c[None,:]-c[:,None]
    count=sums(weights).clip(1)
    total=sums(weights*values)
    cost=sums(weights*values**2)-total**2/count
    dp=np.full((5,n+1),np.inf)
    prev=np.zeros(dp.shape,int)
    dp[0,0]=0
    for k in range(1,5):
        for end in range(k,n+1):
            choices=dp[k-1,:end]+cost[:end,end]
            prev[k,end]=choices.argmin()
            dp[k,end]=choices.min()
    out=np.empty(4,'f')
    end=n
    for k in range(4,0,-1):
        j=prev[k,end]
        out[k-1]=total[j,end]/count[j,end]
        end=j
    assert end==0 and (np.diff(out)>0).all()
    return out


def check():
    for x in [np.array([.5,.5,.8,.9]),np.array([.5,.6,.7,.7,.8,.85,.9,.99,1.]),
              np.linspace(.5,1,9)]:
        best=min(sum(((a-a.mean())**2).sum() for a in np.split(x,j))
                 for j in combinations(range(1,len(x)),3))
        assert abs(((x[:,None]-centers(x))**2).min(1).sum()-best)<1e-10


def fit(records):
    from coarse_codec import divisors
    x=divisors(records[records.any(1),56:58])
    levels=np.stack([centers(col) for col in x.T])
    assert levels.nbytes==32 and levels.min()>=.5 and levels.max()<=1
    return levels


if __name__=='__main__':
    check()
    from breadth import run,threadpool_limits
    with threadpool_limits(1):
        run(coarse=True,learned=True)
