from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from stability64 import model,enroll,features,np,read
from pairs90 import measure,report,fit,threadpool_limits,save,ROOT


def samples(data,m,stable,start):
    d={k:v[:,(np.arange(4)*3+start)%12].reshape(-1,v.shape[-1]) for k,v in data.items()}
    blob=enroll(d,m,stable)
    return features(m,blob,{k:v[1::2] for k,v in d.items()},stable)


def training(d,m,stable):
    n=len(d['lab'])
    x=np.vstack([samples(d,m,stable,i) for i in range(12)])
    i=np.arange(len(x))//2%n
    j=np.arange(n)
    y=i[:,None]==j
    q=(i[:,None]//4)==(j//4)
    return x.reshape(y.size,-1),y.ravel(),q.ravel()


def score(x,pipe):
    s=pipe.decision_function(x.reshape(-1,x.shape[2])).reshape(x.shape[:2])
    return [(s[i*8:i*8+4,i*4:i*4+2],s[[8*i+4,8*i+7],i*4:i*4+2]) for i in range(len(s)//8)]


def run():
    d=read('stability')
    groups=[{k:v[i*140:(i+1)*140] for k,v in d.items()} for i in range(3)]
    results=[]
    for i in range(3):
        tr,cal,ev=groups[(i+1)%3],groups[(i+2)%3],groups[i]
        m=model(tr)
        for stable in [False,True]:
            x,y,q=training(tr,m,stable)
            a=samples(cal,m,stable,0)
            b=samples(ev,m,stable,0)
            for local in [True,False]:
                mask=q if local else slice(None)
                for tree in [False,True]:
                    if tree:
                        pipe=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=64,
                            class_weight='balanced',early_stopping=False,l2_regularization=2,random_state=2026)
                    else:
                        pipe=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000))
                    pipe.fit(x[mask],y[mask])
                    t,g=fit(measure(score(a,pipe)),'joint')
                    mats=score(b,pipe)
                    for stratum,z in [('all',mats),('early',mats[:17]),('late',mats[17:])]:
                        r=report(z,t,g)
                        results.append(dict(stable=stable,local=local,tree=tree,group=i,stratum=stratum,cut=t,gap=g,**r))
        print('done',i,flush=True)
    for st in [False,True]:
        for lo in [False,True]:
            for tree in [False,True]:
                rows=[a for a in results if a['stratum']=='all' and (a['stable'],a['local'],a['tree'])==(st,lo,tree)]
                total={k:sum(a[k] for a in rows) for k in r}
                results.append(dict(stable=st,local=lo,tree=tree,group='pooled',stratum='all',cut='',gap='',**total))
                print(st,lo,tree,total['correct'],total['unknown'],total['false_pairs'],total['rank'])
    save(ROOT/'stability.csv',results)


if __name__=='__main__':
    with threadpool_limits(3):
        run()
