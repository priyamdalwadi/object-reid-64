"""Share 160 signs across two independently normalized scores."""
from record64 import np,normalize


def merge(pack,aux,width,branch):
    m,q,p,v,ok,r=pack
    assert width in (32,64)
    start=20-width//8
    r=r.copy()
    m=dict(m,suffix_width=width)
    if branch=='pad':
        r[:,start:20]=0
    else:
        l,y,_,_,use,b=pack if aux is None else aux
        assert np.array_equal(use,ok) and np.array_equal(b.any(1),r.any(1))
        r[:,start:20]=b[:,start:20]
        suffix=normalize(y['low']-l['low_mean'])@l['low_proj'][:,8*start:160]
        q=dict(q,suffix=normalize(suffix))
    return m,q,p,v,ok,r


def split_scores(m,q,r):
    w=m['suffix_width']
    n=160-w
    signs=2.*np.unpackbits(r[:,:20],axis=1)-1
    query=normalize(normalize(q['low']-m['low_mean'])@m['low_proj'][:,:n])
    cos=(np.where(r.any(1),r[:,56],128).astype(float)-128)/127
    factor=np.sqrt((1+cos)/2).clip(.5)
    prefix=(query.astype(float)@signs[:,:n].T/np.sqrt(n)/factor).clip(-1,1)
    suffix=None
    if 'suffix' in q:
        suffix=q['suffix'].astype(float)@signs[:,n:].T/np.sqrt(w)
    else:
        assert not r[:,n//8:20].any()
    return prefix,suffix
