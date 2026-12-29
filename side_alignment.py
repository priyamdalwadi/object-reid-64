"""Paired orthogonal mapping from sides to the enrollment frame."""
from surface import (experiment,split,coverage,read,datasets,np,save,ROOT,threadpool_limits)
from look_data import pack,compare,subset
from record64 import normalize


def transform(x,center,factor):
    a=x[1::2].astype(float)
    b=normalize(x[::2].astype(float).reshape(240,2,-1).mean(1)).repeat(2,axis=0)
    assert a.shape==b.shape==(480,768)
    for v in (a,b):
        assert np.allclose(np.linalg.norm(v,axis=1),1.)
    def within(v):
        z=v.reshape(6,80,-1)
        return (z-z.mean(1,keepdims=True)).reshape(v.shape)
    c=within(a).T@within(b) if center else a.T@b
    sv=np.linalg.svd(c,compute_uv=False)
    rank=(sv>sv[0]*1e-10).sum()
    assert 0<rank<=240
    eye=np.eye(len(c))
    penalty=factor*sv.sum()/240
    u,s,vt=np.linalg.svd(c+penalty*eye)
    r=u@vt
    err=abs(r.T@r-eye).max()
    assert err<1e-10 and s[-1]>1e-12
    moved=a@r
    def cosine(y):
        return (y*b).sum(1).mean()
    return r,dict(rank=rank,penalty=penalty,minimum=s[-1],orthogonality=err,
                  before=cosine(a),after=cosine(moved),motion=np.linalg.norm(moved-a,axis=1).mean())


def factory(train,center,factor,arm,logs):
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    query={}
    for k,bits in [('low',256),('sig',128)]:
        x=train[k]
        mu=model[k+'_mean']=x.mean(0)
        p=model[k+'_proj']=np.random.default_rng(2026).normal(size=(x.shape[1],bits)).astype('f')
        z=normalize(x-mu)
        r,stats=transform(z,center,factor)
        q=query[k+'_proj']=r@p
        assert np.allclose(z[1::2]@q,(z[1::2]@r)@p,atol=1e-10)
        logs.append(dict(arm=arm,branch=k,extra_bytes=q.nbytes,**stats))
    reference={}
    for key,width in [('low',256),('sig',128)]:
        reference[key+'_mean']=train[key].mean(0)
        reference[key+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
    def inputs(d):
        blob=pack(model,d,2)
        assert len(blob)==64*(len(d['lab'])//4)
        probes=subset(d,slice(1,None,2))
        # The encoder and decoder have separate projection matrices.
        _,x=compare({**model,**query},blob,probes)
        assert blob==pack(reference,d,2)
        assert np.isfinite(x).all() and (x[:,:,-1]>0).all()
        return x
    return inputs


def main():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    panels=[('original',old,old['lab'][:,None])]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            assert len(clean[cat])*4==len(d['lab'])
            panels.append((cat,d,d['lab'][:,None]))
    logs=[]
    rows=experiment(order,panels,0,'base')
    for center in [False,True]:
        for factor in [.25,1.]:
            arm=('panel' if center else 'global')+str(factor)
            def build(train):
                return factory(train,center,factor,arm,logs)
            rows.extend(experiment(order,panels,0,arm,build))
    save(ROOT/'side-alignment.csv',rows)
    save(ROOT/'side-alignment-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
