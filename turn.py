import numpy as np
from quarter_final import ROOT,subset,compare,encode,save,read,fit,measurements,report
from quarter_profile import train_model
from record64 import normalize
from threadpoolctl import threadpool_limits


def panel(data,i,n=140):
    return subset(data,slice(i*n*4,(i+1)*n*4))


def pack(model,d,views):
    g=subset(d,slice(0,None,4))
    if views==2:
        for k in ['low','sig']:
            m=model[k+'_mean']
            g[k]=normalize(d[k][::2]-m).reshape(-1,2,len(m)).mean(1)+m
        v=d['lab'][::2].reshape(-1,2,4,4).astype(float)
        g['lab']=np.rint(v.sum(1)/np.maximum(1,(v[:,:,:,:1]>0).sum(1))).astype('u1').reshape(-1,16)
    return encode(model,g)


def train(method,d,views):
    model=read('neural512' if method=='neural' else 'log-base')
    if method!='frozen':
        x=compare(model,pack(model,d,views),subset(d,slice(1,None,2)))[1]
        scaler,clf=train_model(x).steps
        model.update(mean=scaler[1].mean_,scale=scaler[1].scale_,weights=clf[1].coef_[0],offset=clf[1].intercept_[0])
    return model


def prepare(model,d,views):
    blob=pack(model,subset(d,slice(88)),views)
    assert len(blob)==1408
    j=np.arange(22,len(d['lab'])//4)
    return blob,subset(d,np.r_[np.arange(1,88,2),4*j+1+2*(j%2)])


def score(model,blob,q):
    s=compare(model,blob,q)[0]
    return s[:44],s[44:]


def summary(mats,t,g):
    s=np.vstack([v for mat in mats for v in mat])
    return dict(ties=int(((s==s.max(1,keepdims=True)).sum(1)>1).sum()),**report(mats,t,g))


def run():
    data=read('turn-dev')
    rows=[]
    for method in ['frozen','refit','neural']:
        for views in [1,2]:
            parts=[]
            for i in range(3):
                model=train(method,panel(data,(i+1)%3),views)
                if method=='frozen':
                    t,g=4.254668616680733,0
                else:
                    cal=score(model,*prepare(model,panel(data,(i+2)%3),views))
                    t,g=fit(measurements([cal]),'joint')
                r=summary([score(model,*prepare(model,panel(data,i),views))],t,g)
                parts.append(r)
                rows.append(dict(method=method,views=views,panel=i,cut=t,gap=g,**r))
            agg={k:sum(d[k] for d in parts) for k in r}
            rows.append(dict(method=method,views=views,panel='pooled',cut='',gap='',**agg))
            print(method,views,agg)
    save(ROOT/'turn-results.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
