"""Pairwise image comparator with enrollment stability in a 64-byte record."""
import numpy as np
from turn import read,pack,compare
from record64 import normalize

KEEP=np.r_[0:24,32:64]


def model(fit):
    m=read('log-base')
    for k in ['low','sig']:
        m[k+'_mean']=fit[k].mean((0,1))
    m['low_proj'][:,192:]=0
    return m


def enroll(d,m,stable):
    g=np.frombuffer(pack(m,d,2),'u1').reshape(-1,64)[:,KEEP]
    geo=d['geo'][::2].reshape(-1,2,4).astype(float)
    shape=np.rint(geo.sum(1)/np.maximum((geo[:,:,:1]>0).sum(1),1))
    extras=[]
    for k in ['low','sig']:
        u=normalize(d[k][::2]-m[k+'_mean']).reshape(len(g),2,-1)
        extras.append(127.5*(1+(u[:,0]*u[:,1]).sum(1)))
    for a in (geo[:,:,0],geo[:,:,1]-geo[:,:,0]):
        extras.append(abs(a[:,0]-a[:,1]))
    v=np.rint(np.column_stack(extras)).clip(0,255)
    rec=np.hstack([g,shape,v*int(stable)]).astype('u1')
    assert rec.nbytes==64*len(g)
    return rec.tobytes()


def features(m,blob,q,stable):
    rec=np.frombuffer(blob,'u1').reshape(-1,64)
    g=np.zeros_like(rec)
    g[:,KEEP]=rec[:,:56]
    x=compare(m,g.tobytes(),q)[1]
    a=rec[None,:,56:60].astype(float)
    b=q['geo'][:,None].astype(float)
    delta=abs(a-b)
    height=abs((a[:,:,1]-a[:,:,0])-(b[:,:,1]-b[:,:,0]))
    x=np.concatenate([x[:,:,:10],x[:,:,-1:],np.log1p(delta),np.log1p(height[:,:,None])],axis=2)
    if stable:
        v=np.broadcast_to(rec[None,:,60:].astype(float),x.shape[:2]+(4,))
        w=np.log1p(np.abs(v-[255,255,0,0]))
        x=np.concatenate([x,w,x[:,:,[0,1,11,15]]*w],axis=2)
    return x
