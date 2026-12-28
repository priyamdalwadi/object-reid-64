"""Decode sign vectors using a shared row-space projector."""
import numpy as np


def projector(p):
    f=p.astype(float)
    r=f.T@f/f.shape[1]
    assert np.allclose(r,r.T) and np.max(abs(r@r-r))<1e-6
    return r


def recover(signs,r,steps):
    def project(v):
        a=v@r
        n=np.linalg.norm(a,axis=1,keepdims=True)
        return np.divide(a,n,out=np.zeros_like(a),where=n>=1e-12)
    x=project(signs)
    margin=.3/np.sqrt(signs.shape[1])
    for _ in range(steps):
        x=project(signs*np.maximum(signs*x,margin))
    return x
