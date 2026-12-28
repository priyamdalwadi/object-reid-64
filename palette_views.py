"""Reconstruct approximate chromatic endpoints using a four-byte field."""
import numpy as np


def code(e):
    diff=e[:,0]-e[:,1]
    first=diff[np.arange(len(e)),(diff!=0).argmax(1)]
    signs=np.where(diff==0,first[:,None],diff)>0
    tv=np.rint(127.5*abs(diff).sum(1)).astype('u1')
    return np.column_stack([np.packbits(signs,axis=1),tv])


def endpoints(unit,field):
    p=unit**2
    signs=np.unpackbits(field[:,:3],axis=1).astype(bool)
    tv=field[:,3:4].astype(float)/255
    plus,minus=p*signs,p*(~signs)
    a,b=plus.sum(1,keepdims=True),minus.sum(1,keepdims=True)
    d=np.minimum(tv/2,np.minimum(a,b))
    change=d*(plus/a.clip(1e-14)-minus/b.clip(1e-14))
    pair=np.stack([p+change,p-change])
    assert pair.min()>=-1e-12 and np.allclose(pair.mean(0),p)
    assert np.allclose(pair.sum(2),p.any(1))
    return pair.clip(0),tv.T,d.T


def score(unit,field,query,similarity,mode):
    pair,tv,_=endpoints(unit,field)
    bc=np.sqrt(query)@np.sqrt(pair).transpose(0,2,1)
    s=1-np.log1p(20*(1-bc.clip(0,1)))/np.log(21)
    s[:,~query.any(1)]=0
    s[:,:,~unit.any(1)]=0
    high,low=s.max(0),s.min(0)
    value=np.broadcast_to(tv,similarity.shape)
    return {'max':high,'min':low,'variation':np.dstack([similarity,value]),
            'all':np.dstack([similarity,high,low,value])}[mode]
