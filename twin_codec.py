"""Two independent 8-byte square-root histogram codes."""
from math import comb
import numpy as np
from record64 import normalize

TOTAL={24:53,32:36}


POOLED={24:434,32:201,48:98,64:69,96:48}


def rank(row,size=8):
    pos=-1
    value=1
    for j,x in enumerate(row[:-1],1):
        pos+=int(x)+1
        value+=comb(pos,j)
    return value.to_bytes(size,'little')


def unrank(word,n):
    value=int.from_bytes(word,'little')-1
    if value<0:
        return [0]*n
    k=(TOTAL if len(word)==8 else POOLED)[n]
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
    size=16 if kind in ('plain','pooled') else 8
    if size==16:
        e=e.mean(1,keepdims=True)
    x=np.sqrt(e.reshape(-1,n))
    if kind in ('direct','plain'):
        bits=size*8//n
        d=np.rint(((1<<bits)-1)*x).astype('u1')
        planes=(d[:,:,None]>>np.arange(bits)[::-1])&1
        code=np.packbits(planes.reshape(len(x),size*8),axis=1)
    else:
        assert kind in ('enum','pooled')
        k=(TOTAL if size==8 else POOLED)[n]
        assert comb(k+n-1,n-1)<2**(8*size)<=comb(k+n,n-1)
        d=np.zeros_like(x,dtype=int)
        words=[]
        for j,row in enumerate(x):
            if not row.any():
                words.append(bytes(size))
                continue
            scaled=row*k/row.sum()
            d[j]=np.floor(scaled)
            idx=np.argsort(d[j]-scaled,kind='stable')
            d[j,idx[:k-d[j].sum()]]+=1
            assert d[j].sum()==k
            words.append(rank(d[j],size))
        code=np.frombuffer(b''.join(words),'u1')
    return code.reshape(-1,16),d.reshape(-1,16//size,n)


def decode(code,n,kind):
    size=16 if kind in ('plain','pooled') else 8
    assert code.shape[1]==16 and code.dtype==np.uint8
    if kind in ('direct','plain'):
        bits=size*8//n
        d=(np.unpackbits(code,axis=1).reshape(-1,n,bits)<<np.arange(bits)[::-1]).sum(2)
    else:
        d=np.array([unrank(w.tobytes(),n) for w in code.reshape(-1,size)])
    return d.reshape(-1,16//size,n)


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
    widths=pack[-1][:,60:63] if pack[0].get('breadth') else None
    (x,valid),(part,last)=compare_panel((*pack[:-1],base),{},-1,False,code[:,:12],widths)
    decoded=decode(np.hstack([part,last]),e.shape[-1],kind)
    assert np.array_equal(decoded[good],d[good]) and not decoded[~good].any()
    x[:,:,4]=0
    sim=score(decoded,query,rule)
    assert np.isfinite(sim).all()
    if pack[0].get('extra_rows',False):
        delta=abs(255*pack[3][:,None,:2]-base[None,:,58:60].astype(float))
        return (np.dstack([x,sim,np.log1p(delta)]),valid),decoded
    return (np.dstack([x,sim]),valid),decoded
