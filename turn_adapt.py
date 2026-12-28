import numpy as np
from turn_geometry import (data,rows,setup,gallery,inputs,panel_score,train_model,read,
                           ROOT,save,threadpool_limits,fit,measurements,summary)


def adapt(d,width,views,white):
    if width==48:
        m,keep,mode=read('log-base'),np.arange(64),'pad'
    else:
        m,keep=setup(width)
        mode='position'
    for k in ['low','sig']:
        a=d[k][::2].reshape(-1,2,d[k].shape[1])[:,:views].mean(1).astype(float)
        m[k+'_mean']=a.mean(0).astype('f')
        if white:
            u,s,v=np.linalg.svd(a-a.mean(0),full_matrices=False)
            w=(1+s**2/(.1*(s@s)/a.shape[1]))**(-.25)
            p=m[k+'_proj']
            m[k+'_proj']=(p+v.T@((w-1)[:,None]*(v@p))).astype('f')
    return m,keep,views,mode


def learn(d,args,hard):
    m,keep,views,mode=args
    x=inputs(m,keep,gallery(m,keep,d,views,mode),rows(d,slice(1,None,2)),mode)
    pipe=train_model(x)
    if hard:
        n=x.shape[1]
        y=np.arange(2*n)[:,None]//2==np.arange(n)
        a=x.reshape(-1,x.shape[-1])
        scores=pipe.decision_function(a).reshape(y.shape)
        scores[y]=-np.inf
        weights=np.where(y,1.,.5)
        weights[np.arange(2*n),scores.argmax(1)]+=.5*(n-1)
        assert np.allclose(weights[~y].sum(),(~y).sum())
        pipe.fit(a,y.ravel(),logisticregression__sample_weight=weights.ravel())
    return pipe


def run():
    d=data('turn-dev')
    p=[rows(d,slice(i*560,(i+1)*560)) for i in range(3)]
    results=[]
    for width in [48,46]:
        for views in [1,2]:
            for white in [False,True]:
                for hard in [False,True]:
                    parts=[]
                    meta=dict(bytes_neural=width,views=views,white=white,hard=hard)
                    for i in range(3):
                        tr=p[(i+1)%3]
                        args=adapt(tr,width,views,white)
                        pipe=learn(tr,args,hard)
                        cal=panel_score(p[(i+2)%3],*args,pipe)
                        t,g=fit(measurements([cal]),'joint')
                        r=summary([panel_score(p[i],*args,pipe)],t,g)
                        parts.append(r)
                        results.append(dict(**meta,panel=i,cut=t,gap=g,**r))
                    agg={k:sum(a[k] for a in parts) for k in r}
                    results.append(dict(**meta,panel='pooled',cut='',gap='',**agg))
                    print(width,views,int(white),int(hard),*(agg[k] for k in ['rank1','correct','unknown','false_pairs']),flush=True)
    save(ROOT/'adapt.csv',results)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
