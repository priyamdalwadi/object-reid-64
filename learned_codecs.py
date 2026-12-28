"""Training-only transforms. Gallery scoring decodes packed bytes only."""
import numpy as np
from vehicle_nive import unit


def whiten(x,groups,labels):
    d = x.shape[1]
    moment = np.zeros((d,d))
    for key in np.unique(groups):
        rows = np.flatnonzero(groups==key)
        a,b = np.triu_indices(len(rows),1)
        ok = labels[rows[a]]!=labels[rows[b]]
        delta = (x[rows[a[ok]]]-x[rows[b[ok]]]).astype(float)
        assert len(delta)>0
        moment += delta.T@delta/len(delta)
    moment /= len(np.unique(groups))
    val,vec = np.linalg.eigh(moment)
    w = (vec/np.sqrt(np.maximum(1e-8,.5*(val+val.mean()))))@vec.T
    return x.mean(0),w.astype('f')


def rotate(cross):
    u,_,vt = np.linalg.svd(cross,full_matrices=False)
    return u@vt


def itq(x):
    _,sv,vt = np.linalg.svd(x.astype(float),full_matrices=False)
    rank = int((sv>sv[0]*max(x.shape)*np.finfo('f').eps).sum())
    p = vt[:512].T.astype('f')
    y = x@p
    r = np.linalg.qr(np.random.default_rng(2026).normal(size=(512,512)))[0].astype('f')
    for _ in range(20):
        target = np.where(y@r>=0,1,-1).astype('f')
        r = rotate(y.T@target)
    return p@r,rank


def assign(blocks,centers):
    offset = (centers**2).sum(2)[:,None,:]
    return (offset-2*(blocks@centers.transpose(0,2,1))).argmin(2).astype('uint8')


def blocks(x):
    return np.ascontiguousarray(x.reshape(len(x),128,-1).transpose(1,0,2))


def learn_pq(x,centers=None):
    b = blocks(x)
    if centers is None:
        centers = b[:,np.random.default_rng(2026).choice(len(x),16,replace=False)].copy()
    eye = np.eye(16,dtype='f')
    for _ in range(12):
        hot = eye[assign(b,centers)].transpose(0,2,1)
        counts = hot.sum(2,keepdims=True)
        centers = np.where(counts>0,(hot@b)/np.maximum(1,counts),centers)
    return centers


def reconstruct(x,centers):
    z = assign(blocks(x),centers).T
    packed = (z[:,::2]<<4) | z[:,1::2]
    assert packed.dtype==np.uint8 and packed.nbytes==64*len(x)
    code = np.stack([packed>>4,packed&15],2).reshape(len(x),128)
    assert np.array_equal(z,code)
    return centers[np.arange(128),code].reshape(len(x),-1)


def transforms(train):
    d = train.shape[1]
    mean = train.mean(0)
    x = train-mean
    yield 'float',None,None,None,0,0
    random = np.random.default_rng(2026).normal(size=(d,512)).astype('f')
    yield 'random',None,random,None,random.nbytes,0
    p,rank = itq(x)
    yield 'ITQ',mean,p,None,mean.nbytes+p.nbytes,rank
    centers = learn_pq(x)
    yield 'PQ',mean,None,centers,mean.nbytes+centers.nbytes,0
    y = x
    for _ in range(5):
        r = rotate(x.T@reconstruct(y,centers))
        y = x@r
        centers = learn_pq(y,centers)
    yield 'OPQ',mean,r,centers,mean.nbytes+r.nbytes+centers.nbytes,0


def similarities(x,n,name,mu,p,centers):
    if mu is not None:
        x = x-mu
    if p is not None:
        x = x@p
    g,q = x[:n],x[n:]
    if name=='float':
        yield name,q@g.T,4*x.shape[1]
    elif centers is not None:
        gallery = reconstruct(g,centers)
        d = (q*q).sum(1)[:,None]+(gallery*gallery).sum(1)[None,:]-2*q@gallery.T
        yield name,-d,64
    else:
        codes = np.packbits(g>=0,axis=1)
        assert codes.nbytes==64*n
        gallery = np.unpackbits(codes,axis=1).astype('f')*2-1
        query = (q>=0).astype('f')*2-1
        yield name,(query@gallery.T-512)/2,64
        yield name+'-continuous',unit(q)@gallery.T/np.sqrt(512),64
