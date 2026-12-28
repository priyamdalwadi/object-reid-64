import numpy as np
from turn import panel,read,compare,subset,pack,prepare,measurements,ROOT,save,threadpool_limits
from calibration import floor_for
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

CATS=['CHAIR']*3+['TABLE','SOFA','LAMP']
LABELS=sorted(set(CATS))


def events(d,views):
    model=read('log-base')
    blob=pack(model,d,views)
    q=subset(d,slice(1,None,2))
    assert len(blob)==122*64
    x=compare(model,blob,q)[1]
    y=np.arange(244)[:,None]//2==np.arange(122)
    ix=np.r_[np.arange(44),44+2*np.arange(100)+np.arange(100)%2]
    return x.reshape(-1,15),y.ravel(),x[ix,:22]


def learn(parts,cats):
    x,y,w=map(np.concatenate,zip(*[(x,y,np.full(len(y),1/CATS.count(c))) for c,(x,y,q) in zip(CATS,parts) if c in cats]))
    scale=StandardScaler().fit(x,sample_weight=w)
    clf=LogisticRegression(class_weight='balanced',max_iter=1000).fit(scale.transform(x),y,sample_weight=w)
    return dict(mean=scale.mean_,scale=scale.scale_,weights=clf.coef_[0],offset=clf.intercept_[0])


def project(x,m):
    return ((x-m['mean'])/m['scale'])@m['weights']+m['offset']


def cross(parts,cats):
    result={}
    for c in cats:
        m=learn(parts,[v for v in cats if v!=c])
        scores=[project(q,m) for k,(x,y,q) in zip(CATS,parts) if k==c]
        result[c]=[(s[:44],s[44:]) for s in scores]
    return result


def gates(oof,h,worst):
    groups=list(oof.values()) if worst else [sum(oof.values(),[])]
    def calc(mats):
        k,(t,g,_,_),p=measurements(mats)
        return floor_for(p,len(p)),floor_for(t+h*g,len(t))
    return np.max([calc(m) for m in groups],axis=0)


def result(mats,h,t,g):
    k,u,p=measurements(mats)
    def ok(row):
        a,b,_,_=row
        return (a>=t)&(b>0)&(a+h*b>=g)
    a=ok(k)&k[3]
    return dict(correct=int(sum(a)),wrong=int(sum(ok(k)&~k[3])),rank=int(sum(k[3])),
                both=int(a.reshape(-1,2).all(1).sum()),plus=int(sum(a[::2])),minus=int(sum(a[1::2])),
                known=len(a),unknown=int(sum(ok(u))),absent=len(u[0]),false_pairs=int(sum(p>=(max(t,g) if h==0 else t))),
                pairs=len(p),ties=int(sum(k[1]==0)+sum(u[1]==0)))


def run():
    d=read('opposite')
    rows=[]
    for views in (1,2):
        parts=[events(panel(d,i,122),views) for i in range(6)]
        outer=cross(parts,LABELS)
        inner={c:cross(parts,[v for v in LABELS if v!=c]) for c in LABELS}
        for h in (0,.5):
            for worst in (False,True):
                counts=[]
                for c in LABELS:
                    t,g=gates(inner[c],h,worst)
                    r=result(outer[c],h,t,g)
                    rows.append(dict(views=views,h=h,worst=worst,cat=c,t=t,g=g,**r))
                    counts.append(r)
                total={k:sum(a[k] for a in counts) for k in r}
                rows.append(dict(views=views,h=h,worst=worst,cat='pooled',t='',g='',**total))
                print(views,h,worst,total,flush=True)
    save(ROOT/'opposite-results.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
