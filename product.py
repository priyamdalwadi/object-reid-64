import numpy as np
import csv
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from nonlinear import dataset,IDX,PROBES,norm,save,threshold,ceiling,fixed,threadpool_limits
from texture import distribution

def pooled(x):
    return norm(x[:,IDX].mean(2)).reshape(-1,x.shape[-1])

def codebooks(a,b,k,seed=2026):
    a,b=[z.reshape(len(z),4,-1) for z in (a,b)]
    codes=np.zeros((len(b),b.shape[2]),np.uint8)
    out=np.zeros_like(b)
    for i in range(b.shape[2]):
        r=a[:,:,i].copy()
        tables=[]
        for stage in range(1 if k==256 else 2):
            m=KMeans(k,init='random',random_state=seed,n_init=1,max_iter=50).fit(r)
            tables.append(m.cluster_centers_)
            codes[:,i]|=m.predict(b[:,:,i]-out[:,:,i]).astype('uint8')<<(4*stage)
            r-=tables[-1][m.labels_]
            out[:,:,i]+=tables[-1][(codes[:,i]>>(4*stage))&(k-1)]
    assert codes[0].nbytes==b.shape[2]
    return out.reshape(len(b),-1)

def variants(x,z,d,seed=2026):
    v,w=pooled(x),pooled(z)
    yield 'full',w
    p=PCA(n_components=d,svd_solver='full').fit(x.reshape(-1,x.shape[-1]))
    a,b=p.transform(v),p.transform(w)
    yield 'pca',p.inverse_transform(b)
    scale=np.abs(a).max(0)[:d//4]/127
    u=np.zeros_like(b)
    u[:,:d//4]=np.rint(b[:,:d//4]/scale).clip(-127,127).astype('int8')*scale
    yield 'int8',p.inverse_transform(u)
    for k in (256,16):
        yield 'pq'+str(k),p.inverse_transform(codebooks(a,b,k,seed))

def score(q,g):
    g=norm(g.reshape(q.shape)).transpose(1,2,0)
    return np.stack([np.roll(q,-d//5,axis=1).transpose(1,0,2)@g for d in PROBES])

def report(cases,stem):
    rows=[]
    with open(stem+'-bounds.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','diagnostic_max_recall','max_false'])
        for name,s in cases:
            s=s.astype('d')
            b=ceiling(s)
            print(name,b)
            w.writerow([name,*b])
            c=s[:,:,:14,:14]
            for suffix,t in [('',threshold(c)),('-pos',np.quantile(c[9,:,np.arange(14),np.arange(14)],.15))]:
                rows.extend(fixed(name+suffix,s[:,:,14:,14:],t))
    save(stem+'.csv',rows)

def methods():
    tr,te=dataset()
    h=distribution(te[2])
    for (name,a),(_,b) in zip(*(variants(tr[i],te[i],d) for i,d in enumerate([128,64]))):
        yield name,.5*score(te[0],a)+.25*score(te[1],b)+.25*h

if __name__=='__main__':
    with threadpool_limits(1): report(methods(),'product')
