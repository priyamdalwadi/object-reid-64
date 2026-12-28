"""Exact unfamiliar calibration for uniformly sampled galleries."""
from math import comb
from itertools import combinations
from collections import Counter
from pyramid import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                     audit,threadpool_limits,load_inputs,candidate_scores,
                     measurements,query_offsets,generate,selector_for)
from physical_transfer import MASK


def law(scores,size,beta):
    z=np.sort(scores,axis=1)[:,::-1]
    n=z.shape[1]
    mass=0
    for j in range(1,n-size+2):
        count=comb(n-j-1,size-2)
        mass+=j*count
        top=z[:,:j]
        other=z[:,j:j+1]
        ok=(top>other)&(other>MASK)
        yield (top+beta*(top-other))[ok],top[ok],count
    assert mass==comb(n,size)


def checks():
    z=np.array([[5,4,4,3,1,MASK,MASK],[5,5,4,4,4,4,0],[1]+[MASK]*6],float)
    for size in [2,3,5,7]:
        expected=Counter()
        actual=Counter()
        for row in z:
            for sub in combinations(row,size):
                x,y=sorted(sub,reverse=True)[:2]
                if x>y>MASK:
                    expected[x+.5*(x-y),x]+=1
        for values,tops,count in law(z,size,.5):
            for v,t in zip(values,tops):
                actual[v,t]+=count
        assert actual==expected
        for limit in [0,1,sum(expected.values())//2]:
            h,m,a=cut(list(law(z,size,.5)),limit,4)
            assert m==sum(n for (v,t),n in expected.items() if v>=h)<=limit
            assert a==sum(n for (v,t),n in expected.items() if v>=h and t>=4)


def cut(parts,limit,t):
    # Equal values enter or leave together. Use integer multiplicities throughout.
    values=np.unique(np.concatenate([v for v,_,_ in parts]))
    groups=[(np.sort(v),n) for v,_,n in parts]
    def mass(x):
        return sum(int(len(v)-v.searchsorted(x))*n for v,n in groups)
    lo,hi=-1,len(values)
    while hi-lo>1:
        mid=(lo+hi)//2
        if mass(values[mid])>limit:
            lo=mid
        else:
            hi=mid
    h=np.nextafter(values[lo],np.inf) if lo>=0 else -np.inf
    m=mass(h)
    a=sum(int(((v>=h)&(u>=t)).sum())*n for v,u,n in parts)
    assert a<=m<=limit and (lo<0 or mass(values[lo])>limit)
    return h,m,a


def settings(c):
    cal=[gallery(c,0)[:2]]
    t=np.nextafter(np.sort(measurements(cal)[2])[-25],np.inf)
    yield 'original',.5,t,gates(cal,.5)[1],'',''
    assert c.shape==(280,140)
    z=c[np.arange(140)!=np.arange(280)[:,None]//2].reshape(280,139)
    t=np.nextafter(np.sort(z.ravel())[-1-z.size*24//6116],np.inf)
    assert (z>=t).sum()*6116<=z.size*24
    total=280*comb(139,22)
    for beta in [.25,.5,1.]:
        parts=list(law(z,22,beta))
        for name,limit in [('two',total*2//236),('strict',(total-1)//100)]:
            h,m,a=cut(parts,limit,t)
            yield name,beta,t,h,m/total,a/total


def run():
    checks()
    rows=[]
    old=np.load(ROOT/'physical.npz')
    tables=dict(generate(old,[],{'setup32'}))['setup32']
    memo={}
    bases={}
    prior={(r['mode'],r['scope'],r['panel']):r for r in csv.DictReader((BASE/'pyramid.csv').open())}
    for kind,w in [('eig',12),('eig',16),('qr',16)]:
        mode=f'{kind}-{w}'
        selector=selector_for(kind,w,[],bases)
        source=load_inputs(True,True,selector,palettes=tables,
                           palette_metric='twins-enum-mean',local_detail=np.zeros((1680,4)),
                           dual=('original',0,None,memo))
        for i,model,scale,ca,ev,flags,packs,cohorts,fit_values in source:
            scores=[]
            for data,(pack,values) in zip([ca,ev],packs):
                q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
                off,_=candidate_scores(pack,values,*cohorts['setup'],model,scale)
                s=adjust(masked(model,data),.25*off['maximum'])
                scores.append(np.where(data[1],s-.25*q[:,None],s))
            c,e=scores
            cuts=list(settings(c))
            block=trials(e,140)
            z=np.stack([np.vstack([a,b]) for a,b,_,_ in block])
            assert not ((z>MASK).sum(2)==1).any()
            order=z.argsort(2)
            top,second=np.take_along_axis(z,order[:,:,-2:],2)[:,:,::-1].transpose(2,0,1)
            for name,beta,t,h,m,a in cuts:
                ok=(top>second)&(top>=t)&(top+beta*(top-second)>=h)
                hit=ok[:,:44]&(order[:,:44,-1]==np.arange(44)//2)
                err=ok[:,44:]
                if name=='original':
                    ref,base=hit,err
                for scope,n in [('first',1),('all',140)]:
                    d=audit(block[:n],'sum',t,h,beta)
                    if name=='original':
                        assert all(d[k]==int(prior[mode,scope,str(i)][k]) for k in d)
                    assert d['correct']==hit[:n].sum() and d['unknown']==err[:n].sum()
                    d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                             added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum())
                    rows.append(dict(mode=mode,panel=i,scope=scope,rule=name,beta=beta,
                                     t=t,h=h,confidence_rate=m,cal_unknown_rate=a,**d))
            print(mode,i,flush=True)
    save(ROOT/'exact-gallery.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
