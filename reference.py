from itertools import combinations
from functools import lru_cache
from center import (np,read,panel,pack,compare,subset,project,events,learn,LABELS,CATS,
                    gates,result,ROOT,save,threadpool_limits)

MODES=['none','location','mad','negative','separation']


def support(d):
    m=read('log-base')
    old={k:m[k+'_mean'] for k in ['low','sig']}
    p=np.zeros((12,2,15))
    neg=[]
    for i,j in combinations(range(12),2):
        keep=np.delete(np.arange(12),[i,j])
        for k in old:
            m[k+'_mean']=.5*old[k]+.5*d[k][4*keep].mean(0)
        pair=subset(d,np.r_[4*i:4*i+4,4*j:4*j+4])
        x=compare(m,pack(m,pair,2),subset(pair,slice(1,None,2)))[1]
        p[i]+=x[:2,0]/11
        p[j]+=x[2:,1]/11
        neg.extend([x[:2,1],x[2:,0]])
    return p.reshape(24,15),np.vstack(neg)


def affine(sup,m,mode):
    p,n=[project(x,m) for x in sup]
    mid=np.median(p)
    sep=mid-np.median(n)
    return {'none':(0,1),'location':(mid,1),
            'mad':(mid,max(1,1.4826*np.median(abs(p-mid)))),
            'negative':(n.mean(),max(1,n.std())),
            'separation':(n.mean(),max(1,sep)) if sep>0 else (1e10,1)}[mode]


def setup():
    data=read('opposite')
    panels=[panel(data,i,122) for i in range(6)]
    parts=[events(d,2,.5) for d in panels]
    refs=[support(subset(d,slice(440,None))) for d in panels]
    @lru_cache(None)
    def trained(cats):
        return list(learn(parts,cats))[1]
    def predict(train,c,mode):
        m=trained(tuple(sorted(train)))
        out=[]
        for i,k in enumerate(CATS):
            if k==c:
                u,v=affine(refs[i],m,mode)
                z=(project(parts[i][2],m)-u)/v
                out.append((z[:44],z[44:]))
        return out
    return trained,predict


def run():
    trained,predict=setup()
    rows=[]
    for mode in MODES:
        for h in [0,.5]:
            counts=[]
            for c in LABELS:
                tr=set(LABELS)-{c}
                oof=sum([predict(tr-{v},v,mode) for v in sorted(tr)],[])
                t,g=gates(oof,h)
                r=result(predict(tr,c,mode),h,t,g)
                rows.append(dict(mode=mode,h=h,cat=c,t=t,g=g,**r))
                counts.append(r)
            total={k:sum(a[k] for a in counts) for k in r}
            rows.append(dict(mode=mode,h=h,cat='pooled',t='',g='',**total))
            print(mode,h,total['correct'],total['unknown'],total['false_pairs'],[r['correct'] for r in counts])
    save(ROOT/'reference.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
