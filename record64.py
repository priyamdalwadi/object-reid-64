"""The comparator has access only to a shared model, serialized records and query."""
import numpy as np


def normalize(a):
    return a/np.maximum(1e-12,np.linalg.norm(a,axis=-1,keepdims=True))


def encode(model,items):
    fields=[]
    for key in ['low','sig']:
        x=normalize(items[key]-model[key+'_mean'])
        fields.append(np.packbits(x@model[key+'_proj']>=0,axis=1))
    if model['low_proj'].shape[1]==256:
        fields.append(items['lab'])
    records=np.hstack(fields)
    assert records.shape==(len(x),64) and records.dtype==np.uint8
    return records.tobytes()


def compare(model,blob,queries):
    g=np.frombuffer(blob,np.uint8).reshape(-1,64)
    cursor=0
    parts=[]
    for key in ['low','sig']:
        p=model[key+'_proj']
        size=p.shape[1]//8
        bits=np.unpackbits(g[:,cursor:cursor+size],axis=1).astype('f')*2-1
        q=normalize(normalize(queries[key]-model[key+'_mean'])@p)
        parts.append(q.astype(float)@bits.astype(float).T/np.sqrt(p.shape[1]))
        cursor+=size
    valid=None
    if cursor==48:
        a=g[:,48:].reshape(-1,4,4)
        b=queries['lab'].reshape(-1,4,4)
        ok=(b[:,None,:,0]>0)&(a[None,:,:,0]>0)
        count=ok.sum(2)
        valid=count>0
        delta=np.log1p(abs(b[:,None].astype(float)-a[None]))
        avg=np.where(ok[...,None],delta,0).sum(2)/np.maximum(count,1)[...,None]
        sorted_d=np.where(ok[...,None],delta,np.inf)
        sorted_d[~valid]=0
        sorted_d.sort(axis=2)
        parts.extend(np.moveaxis(avg,2,0))
        for fraction in [.5,.75]:
            pos=np.rint(np.maximum(0,count-1)*fraction).astype(int)
            v=np.take_along_axis(sorted_d,pos[...,None,None],2)[:,:,0]
            parts.extend(np.moveaxis(v,2,0))
        parts.append(ok.mean(2))
    x=np.stack(parts,axis=2).astype(float)
    logits=((x-model['mean'])/model['scale'])@model['weights']+model['offset']
    if valid is not None:
        logits[~valid]=-1e12
    assert np.isfinite(logits).all()
    return logits,x
