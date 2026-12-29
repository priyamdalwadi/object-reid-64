"""From CameraLab after consensus."""
from consensus import (ROOT, features as original, run, LogisticRegression, StandardScaler,
                       np, threadpool_limits, table)


def features(one,two):
    block,x=original(one,two)
    s,_,_,_,probe=block
    n=len(s)
    q=2*probe+np.arange(2*n)%2
    ids=(np.arange(n)[:,None]+np.arange(22))%n
    v=two[1][q[:,:,None],ids[:,None,:]]
    win=s.argmax(2)
    other=np.arange(22)!=win[:,:,None]
    peers=v[other].reshape(n,2*n,21,7)
    best=v[~other].reshape(n,2*n,7)
    assert np.array_equal(best,x[:,:,20:27])
    diff=peers-best[:,:,None]
    rank=1+(diff>0).sum(2)+.5*(diff==0).sum(2)
    assert rank.min()>=1 and rank.max()<=22
    sd=np.maximum(.25,peers.std(2))
    return block,np.dstack([x[:,:,:4],np.log(rank),(best-peers.mean(2))/sd,np.log(sd)])


def train(samples,fold,logs):
    xx,yy=[],[]
    for (_,_,_,right,_),x in samples:
        assert x.shape==(42,84,25) and np.isfinite(x).all()
        valid=x[:,:,2]>0
        xx.append(x[valid])
        yy.append(np.pad(right,((0,0),(0,40)))[valid])
    x,y=np.vstack(xx),np.concatenate(yy)
    scale=StandardScaler().fit(x)
    models={}
    columns=dict(lr4=slice(4),rank=slice(11),z=np.r_[0:4,11:18],full=slice(25))
    for arm,col in columns.items():
        clf=LogisticRegression(C=1,tol=1e-10,max_iter=2000)
        clf.fit(np.ascontiguousarray(scale.transform(x)[:,col]),y,sample_weight=np.full(len(y),1/84))
        assert clf.n_iter_[0]<2000
        models[arm]=clf
        logs.append(dict(fold=fold,arm=arm,valid=len(y),positive=y.sum(),iterations=clf.n_iter_[0]))
    def predict(item):
        (s,m,c,right,probe),v=item
        out=dict(scaled_score=c)
        design=scale.transform(v.reshape(-1,25))
        for arm,clf in models.items():
            score=clf.decision_function(design[:,columns[arm]]).reshape(c.shape)
            out[arm]=np.where(v[:,:,2]>0,score,-np.inf)
        return {arm:(s,m,score,right,probe) for arm,score in out.items()}
    return predict


if __name__=='__main__':
    with threadpool_limits(1):
        run(features,train,'cue-surprise')
    def control(name):
        return [r for r in table(name) if r['arm']=='lr4']
    import csv
    old=control('consensus')
    with (ROOT/'cue-surprise.csv').open() as f:
        new=[r for r in csv.DictReader(f) if r['arm']=='lr4']
    assert len(old)==len(new)==64
    for a,b in zip(old,new):
        assert np.isclose(float(a.pop('h')),float(b.pop('h'))) and a==b
