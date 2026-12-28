from opposite import (np,read,panel,subset,pack,compare,project,measurements,floor_for,
                      CATS,LABELS,StandardScaler,LogisticRegression,result,save,ROOT,threadpool_limits)


def center(ref,a):
    m=read('log-base')
    for k in ('low','sig'):
        assert len(ref[k])==12
        m[k+'_mean']=(1-a)*m[k+'_mean']+a*ref[k].mean(0)
    return m


def events(d,views,a):
    m=center(subset(d,slice(440,None,4)),a)
    d=subset(d,slice(440))
    blob=pack(m,d,views)
    assert len(blob)==110*64
    x=compare(m,blob,subset(d,slice(1,None,2)))[1]
    y=np.arange(220)[:,None]//2==np.arange(110)
    ix=np.r_[np.arange(44),44+2*np.arange(88)+np.arange(88)%2]
    return x.reshape(-1,15),y.ravel(),x[ix,:22]


def learn(parts,cats):
    x,y,w=map(np.concatenate,zip(*[(x,y,np.full(len(y),1/CATS.count(c))) for c,(x,y,q) in zip(CATS,parts) if c in cats]))
    scale=StandardScaler().fit(x,sample_weight=w)
    x=scale.transform(x)
    for hard in [False,True]:
        if hard:
            scores=clf.decision_function(x)
            scores[y]=-np.inf
            z=np.where(y,1.,.5)
            z.reshape(-1,110)[np.arange(len(y)//110),scores.reshape(-1,110).argmax(1)]+=109/2
            w*=z
        clf=LogisticRegression(class_weight='balanced',max_iter=1000).fit(x,y,sample_weight=w)
        yield dict(mean=scale.mean_,scale=scale.scale_,weights=clf.coef_[0],offset=clf.intercept_[0])


def cross(parts,cats,cache,hard):
    out=[]
    for c in cats:
        key=tuple(sorted(set(cats)-{c}))
        if key not in cache:
            cache[key]=list(learn(parts,key))
        for k,(x,y,q) in zip(CATS,parts):
            if c==k:
                s=project(q,cache[key][hard])
                out.append((s[:44],s[44:]))
    return out


def gates(oof,h):
    k,(t,g,_,_),p=measurements(oof)
    return floor_for(p,(len(p)+4)//5),floor_for(t+h*g,len(t))


def run():
    d=read('opposite')
    rows=[]
    for a in [0,.5,1]:
        for views in [1,2]:
            parts=[events(panel(d,i,122),views,a) for i in range(6)]
            cache={}
            for hard in [0,1]:
                for h in [0,.5]:
                    counts=[]
                    meta=dict(a=a,views=views,hard=hard,h=h)
                    for c in LABELS:
                        train=[v for v in LABELS if v!=c]
                        t,g=gates(cross(parts,train,cache,hard),h)
                        scores=[project(q,cache[tuple(train)][hard]) for k,(x,y,q) in zip(CATS,parts) if k==c] if tuple(train) in cache else None
                        if scores is None:
                            cache[tuple(train)]=list(learn(parts,train))
                            scores=[project(q,cache[tuple(train)][hard]) for k,(x,y,q) in zip(CATS,parts) if k==c]
                        r=result([(s[:44],s[44:]) for s in scores],h,t,g)
                        rows.append(dict(**meta,cat=c,t=t,g=g,**r))
                        counts.append(r)
                    total={k:sum(a0[k] for a0 in counts) for k in r}
                    rows.append(dict(**meta,cat='pooled',t='',g='',**total))
                    print(a,views,hard,h,total['correct'],total['unknown'],total['false_pairs'],flush=True)
    save(ROOT/'center.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
