"""Nested category-level mining, verifier training and gallery rejection."""
import csv
from functools import lru_cache
from distribution import (galleries, np, center, subset, read, encode, features, NEW,
                          ROOT, threadpool_limits, StandardScaler, LogisticRegression, save)
from quarter_final import BASE
from calibration import floor_for


def panels():
    d=read('distribution')
    data={}
    for i,(c,refs,blob,q) in enumerate(galleries()):
        z=d['arr_'+str(i)]
        m=center(subset(refs,slice(0,None,4)),.5)
        rec=encode(blob,z,'quantile')
        assert len(rec)==22*64
        x=features(m,rec,q,np.vstack([z[1:88:2],z[88:]]),'quantile')
        assert np.all(x[:,:,6]==1)
        data.setdefault(c,[]).append(x[:,:,:6])
    return data


def truth(x):
    y=np.zeros(x.shape[:2],bool)
    y[np.arange(44),np.arange(44)//2]=True
    return y


def train(samples,C):
    x,y,w=map(np.concatenate,zip(*samples))
    w/=w.mean()
    scaler=StandardScaler().fit(x,sample_weight=w)
    clf=LogisticRegression(C=C,max_iter=1000).fit(scaler.transform(x),y,sample_weight=w)
    def predict(a):
        z=scaler.transform(a.reshape(-1,len(scaler.mean_)))
        s=clf.decision_function(z).reshape(a.shape[:-1])
        assert np.isfinite(s).all()
        return s
    return predict


def winner(x,s):
    order=np.argsort(s,axis=1)
    i=np.arange(len(x))
    a,b=order[:,-1],order[:,-2]
    top=s[i,a]
    gap=top-s[i,b]
    return np.column_stack([top,gap,x[i,a],x[i,a]-x[i,b]])


def labels(x,s):
    # No labels are accessed by winner() or either scoring function.
    return truth(x)[np.arange(len(x)),s.argmax(1)]


def learners(data):
    @lru_cache(None)
    def pair(cats,hard):
        rows=[]
        for c in cats:
            others=tuple(k for k in cats if k!=c)
            for x in data[c]:
                y=truth(x)
                w=np.full(y.shape,.25/((len(x)-44)*22))
                w[:44]=.25/(44*21)
                w[y]=.5/44
                if hard:
                    s=pair(others,False)(x)
                    j=np.where(y,-np.inf,s).argmax(1)
                    assert not y[np.arange(len(x)),j].any()
                    w[~y]*=.5
                    w[np.arange(len(x)),j]+=np.where(np.arange(len(x))<44,.125/44,.125/(len(x)-44))
                assert np.isclose(w.sum(),1) and np.isclose(w[y].sum(),.5)
                rows.append((x.reshape(-1,6),y.ravel(),w.ravel()/len(data[c])))
        return train(rows,1)

    @lru_cache(None)
    def verifier(cats,hard):
        rows=[]
        for c in cats:
            p=pair(tuple(k for k in cats if k!=c),hard)
            cases=[]
            for x in data[c]:
                s=p(x)
                v=winner(x,s)
                cases.append((v,labels(x,s)&(v[:,1]>0)))
            x,y=map(np.concatenate,zip(*cases))
            w=np.where(y,.5/y.sum(),.5/(~y).sum())
            rows.append((x,y,w))
        return train(rows,.1)

    @lru_cache(None)
    def evaluate(cats,c,hard):
        assert c not in cats
        p=pair(cats,hard)
        f=verifier(cats,hard)
        rows=[]
        for x in data[c]:
            s=p(x)
            v=winner(x,s)
            conf=np.column_stack([v[:,0],v[:,0]+.5*v[:,1],f(v)])
            rows.append((v[:,0],v[:,1],conf,labels(x,s),s[~truth(x)]))
        return rows
    return evaluate


def measure(trials,arm):
    top,gap,conf,right,pairs=map(np.concatenate,zip(*trials))
    known=np.concatenate([np.arange(len(t[0]))<44 for t in trials])
    return top,gap,conf[:,arm],right,known,pairs


def run():
    data=panels()
    evaluate=learners(data)
    out=[]
    old={(r['category'],float(r['h'])):r for r in csv.DictReader((BASE/'distribution.csv').open())
         if r['mode']=='quantile'}
    for hard in [False,True]:
        for j,mode in enumerate(['raw','gap','learned']):
            pools={'first_six':[],'last_four':[],'pooled':[]}
            for c in data:
                tr=tuple(sorted(set(data)-{c}))
                inner=sum([evaluate(tuple(k for k in tr if k!=v),v,hard) for v in tr],[])
                _,_,scores,_,known,pairs=measure(inner,j)
                t=floor_for(pairs,(len(pairs)+4)//5)
                g=floor_for(scores[~known],int((~known).sum()))
                a,b,z,right,k,p=measure(evaluate(tr,c,hard),j)
                ok=(a>=t)&(b>0)&(z>=g)
                good=(ok&right)[k]
                r=dict(correct=int(good.sum()),wrong=int((ok&k&~right).sum()),
                       rank=int((right&(b>0)).sum()),both=int(good.reshape(-1,2).all(1).sum()),
                       plus=int(good[::2].sum()),minus=int(good[1::2].sum()),known=int(k.sum()),
                       unknown=int((ok&~k).sum()),absent=int((~k).sum()),
                       false_pairs=int((p>=(max(t,g) if j==0 else t)).sum()),pairs=len(p),ties=int((b==0).sum()))
                if not hard and j<2:
                    assert all(r[key]==int(old[c,j*.5][key]) for key in r), (c,j,r)
                out.append(dict(hard=hard,mode=mode,category=c,t=t,g=g,**r))
                pools['last_four' if c in NEW else 'first_six'].append(r)
                pools['pooled'].append(r)
            for name,counts in pools.items():
                agg={key:sum(a[key] for a in counts) for key in r}
                out.append(dict(hard=hard,mode=mode,category=name,t='',g='',**agg))
                if name=='pooled':
                    print(hard,mode,agg,flush=True)
    save(ROOT/'rivals.csv',out)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
