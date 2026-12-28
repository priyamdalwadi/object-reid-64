"""Two independent 8-byte square-root histogram codes."""
from math import comb
import numpy as np
from record64 import normalize

TOTAL={24:53,32:36}


def rank(row):
    pos=-1
    value=1
    for j,x in enumerate(row[:-1],1):
        pos+=int(x)+1
        value+=comb(pos,j)
    return value.to_bytes(8,'little')


def unrank(word,n):
    value=int.from_bytes(word,'little')-1
    if value<0:
        return [0]*n
    k=TOTAL[n]
    pos=k+n-2
    stops=[pos+1]
    for j in range(n-1,0,-1):
        while comb(pos,j)>value:
            pos-=1
        value-=comb(pos,j)
        stops.append(pos)
        pos-=1
    assert value==0
    return [a-b-1 for a,b in zip(stops,stops[1:]+[-1])][::-1]


def encode(e,kind):
    n=e.shape[-1]
    x=np.sqrt(e.reshape(-1,n))
    if kind=='direct':
        bits=64//n
        d=np.rint(((1<<bits)-1)*x).astype('u1')
        planes=(d[:,:,None]>>np.arange(bits)[::-1])&1
        code=np.packbits(planes.reshape(len(x),64),axis=1)
    else:
        assert kind=='enum'
        k=TOTAL[n]
        assert comb(k+n-1,n-1)<2**64<=comb(k+n,n-1)
        d=np.zeros_like(x,dtype=int)
        words=[]
        for j,row in enumerate(x):
            if not row.any():
                words.append(bytes(8))
                continue
            scaled=row*k/row.sum()
            d[j]=np.floor(scaled)
            idx=np.argsort(d[j]-scaled,kind='stable')
            d[j,idx[:k-d[j].sum()]]+=1
            assert d[j].sum()==k
            words.append(rank(d[j]))
        code=np.frombuffer(b''.join(words),'u1')
    return code.reshape(-1,16),d.reshape(-1,2,n)


def decode(code,n,kind):
    assert code.shape[1]==16 and code.dtype==np.uint8
    if kind=='direct':
        bits=64//n
        d=(np.unpackbits(code,axis=1).reshape(-1,n,bits)<<np.arange(bits)[::-1]).sum(2)
    else:
        d=np.array([unrank(w.tobytes(),n) for w in code.reshape(-1,8)])
    return d.reshape(-1,2,n)


def score(d,query,rule):
    roots=normalize(d.astype(float))
    if rule=='mean':
        r=normalize(np.sqrt((roots**2).sum(1)))
        bc=np.sqrt(query)@r.T
    else:
        assert rule=='max'
        bc=(np.sqrt(query)@roots.transpose(1,2,0)).max(0)
    return 1-np.log1p(20*(1-bc.clip(0,1)))/np.log(21)


def pair(pack,e,query,kind,rule):
    from stripes import compare_panel
    code,d=encode(e,kind)
    base=pack[-1].copy()
    good=base.any(1)
    base[good,60:64]=code[good,12:]
    (x,valid),(part,last)=compare_panel((*pack[:-1],base),{},-1,False,code[:,:12])
    decoded=decode(np.hstack([part,last]),e.shape[-1],kind)
    assert np.array_equal(decoded[good],d[good]) and not decoded[~good].any()
    x[:,:,4]=0
    sim=score(decoded,query,rule)
    assert np.isfinite(sim).all()
    return (np.dstack([x,sim]),valid),decoded
