from stability import (np,read,model,samples,score,report,measure,fit,threadpool_limits,
                       make_pipeline,StandardScaler,LogisticRegression,ROOT,save)
from record64 import normalize
from pairwise import oracle


def bound(parts):
    best={(0,0):0}
    for (t,g,c,right),(u,h,_,_),p in parts:
        opts=[(0,0,0)]
        for cut in np.unique(t[right]):
            opts.append((int(sum(p>=cut)),int(sum((u>=cut)&(h>0))),int(sum(right&(t>=cut)))))
        new={}
        for (a,b),v in best.items():
            for f,w,r in opts:
                if a+f<=8 and b+w<=2:
                    key=(a+f,b+w)
                    new[key]=max(new.get(key,0),v+r)
        best=new
    return max(best.values())


def whiten(ds):
    for k in ['low','sig']:
        x=ds[0][k]
        diff=(x-np.roll(x,3,axis=1)).reshape(-1,x.shape[-1]).astype(float)
        e,v=np.linalg.eigh(diff.T@diff)
        mat=((v*(1+e/e.mean())**(-.5))@v.T).astype('f')
        for d in ds:
            d[k]=d[k]@mat


def variants(d,m,i):
    x=samples(d,m,False,i)
    yield x.copy()
    for mode in ['projected','full']:
        for j,k in enumerate(['low','sig']):
            a=normalize(d[k][:,(i+np.arange(4)*3)%12]-m[k+'_mean'])
            q=a[:,1::2].reshape(-1,a.shape[-1])
            g=a[:,::2].mean(1)
            if mode=='projected':
                q=q@m[k+'_proj']
                g=g@m[k+'_proj']
            x[:,:,j]=normalize(q)@normalize(g).T
        yield x.copy()


def main():
    data=read('stability')
    rows=[]
    impostors=[]
    for white in [False,True]:
        groups=[[] for _ in range(3)]
        for i in range(3):
            tr,cal,ev=[{k:v[j*140:(j+1)*140] for k,v in data.items()} for j in [(i+1)%3,(i+2)%3,i]]
            if white:
                whiten([tr,cal,ev])
            m=model(tr)
            idx=np.arange(280)[:,None]//2
            mate=np.arange(140)==idx
            q=idx//4==np.arange(140)//4
            y=np.tile(mate[q],12)
            train=np.concatenate([np.stack([x[q] for x in variants(tr,m,j)]) for j in range(12)],axis=1)
            for j,(x,a,b) in enumerate(zip(train,variants(cal,m,0),variants(ev,m,0))):
                pipe=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000)).fit(x,y)
                contrib=pipe[0].transform(x)*pipe[1].coef_
                for index in np.argsort(np.where(y,-np.inf,contrib.sum(1)))[-3:]:
                    v=contrib[index]
                    impostors.append(dict(fold=i,white=white,branch=j,train_index=index,
                          neural=v[:2].sum(),appearance=v[2:11].sum(),geometry=v[11:].sum(),coverage=x[index,10]))
                t,g=fit(measure(score(a,pipe)),'joint')
                mats=score(b,pipe)
                r=report(mats,t,g)
                groups[j].append((measure(mats),r))
                rows.append(dict(white=white,branch=j,fold=i,t=t,g=g,raw_bound='',joint_bound='',**r))
        for j,parts in enumerate(groups):
            metrics,results=zip(*parts)
            total={k:sum(a[k] for a in results) for k in r}
            raw,joint=bound(metrics),oracle(metrics)
            rows.append(dict(white=white,branch=j,fold='pooled',t='',g='',raw_bound=raw,joint_bound=joint,**total))
            print(white,j,total['correct'],total['unknown'],total['false_pairs'],total['rank'],raw,joint,flush=True)
    save(ROOT/'precision.csv',rows)
    save(ROOT/'impostors.csv',impostors)


if __name__=='__main__':
    with threadpool_limits(2):
        main()
