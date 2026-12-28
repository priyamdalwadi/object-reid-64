from functools import lru_cache
from itertools import combinations
from roles import (csv,BASE,np,ROOT,subset,read,truth,features,galleries,
                   NEW,save,threadpool_limits,inputs,logistic,score,pack,result)
from center import measurements,floor_for


def support(d,z):
    p=np.zeros((12,2,6))
    neg=[]
    m=read('log-base')
    for i,j in combinations(range(12),2):
        keep=4*np.delete(np.arange(12),[i,j])
        idx=np.r_[4*i:4*i+4,4*j:4*j+4]
        pair=subset(d,idx)
        for k in ('low','sig'):
            m[k+'_mean']=d[k][np.r_[keep,keep+2]].mean(0)
        signs=np.frombuffer(pack(m,pair,2),'u1').reshape(2,64)[:,:48]
        bands=z[idx[::2]].reshape(2,2,16)
        assert (bands[:,:,0]>0).all()
        rec=np.hstack([signs,np.rint(bands.mean(1)).astype('u1')])
        assert rec.nbytes==128
        for k in ('low','sig'):
            m[k+'_mean']=d[k][np.r_[keep+1,keep+3]].mean(0)
        x=features(m,rec.tobytes(),subset(pair,slice(1,None,2)),z[idx[1::2]],'quantile')
        p[i]+=x[:2,0,:6]/11
        p[j]+=x[2:,1,:6]/11
        neg.extend([x[:2,1,:6],x[2:,0,:6]])
    return p.reshape(24,6),np.vstack(neg)


def folds(data,refs):
    @lru_cache(None)
    def fit(cats):
        examples=[]
        for c in cats:
            for x in data[c]:
                y=truth(x)
                w=np.full(y.shape,.25/((len(x)-44)*22))
                w[:44]=.25/(44*21)
                w[y]=.5/44
                examples.append((x.reshape(-1,6),y.ravel(),w.ravel()/len(data[c])))
        model=logistic(tuple(map(np.concatenate,zip(*examples))),True)
        means=np.mean([np.mean([means_for(r,model) for r in refs[c]],axis=0) for c in cats],axis=0)
        return model,means

    def means_for(ref,model):
        return np.array([score(a,model).mean() for a in ref])

    def predict(cats,c):
        assert c not in cats
        model,avg=fit(cats)
        out=[]
        for x,r in zip(data[c],refs[c],strict=True):
            s=score(x,model)
            local=means_for(r,model)
            if local[0]<=local[1]:
                local=avg
            g,n=local
            a,b=(local+avg)/2
            mapped=[s,s-(g+n)/2,(s-n)/max(1,g-n),(s-b)/max(1,a-b)]
            if g<=n or a<=b:
                mapped[1:]=[np.full_like(s,-1e10)]*3
            out.append([(v[:44],v[44:]) for v in mapped])
        return out

    for c in data:
        tr=tuple(sorted(set(data)-{c}))
        inner=sum([predict(tuple(k for k in tr if k!=v),v) for v in tr],[])
        yield c,inner,predict(tr,c)


def run():
    z=np.load(ROOT/'reference-quantiles.npy')
    refs={}
    for i,(c,r,_,_) in enumerate(galleries()):
        refs.setdefault(c,[]).append(support(r,z[i]))
    parts=list(folds(inputs('role'),refs))
    prior={r['category']:r for r in csv.DictReader((BASE/'roles.csv').open())
           if r['mode']=='role' and r['h']=='0.5'}
    rows=[]
    for j,name in enumerate(['original','midpoint','separation','shrink']):
        for div in [5,2]:
            pools={'first_six':[],'last_four':[],'pooled':[]}
            for c,inner,ev in parts:
                _,(a,b,_,_),p=measurements([q[j] for q in inner])
                t=floor_for(p,(len(p)+div-1)//div)
                g=floor_for(a+.5*b,len(a))
                test=[q[j] for q in ev]
                r=result(test,.5,t,g)
                if j==0 and div==5:
                    assert all(int(prior[c][k])==r[k] for k in r)
                _,(u,v,_,_),_=measurements(test)
                rows.append(dict(mode=name,budget=1/div,category=c,t=t,g=g,
                                 unknown_p99=np.quantile(u+.5*v,.99),**r))
                pools['last_four' if c in NEW else 'first_six'].append(r)
                pools['pooled'].append(r)
            for label,items in pools.items():
                agg={k:sum(a[k] for a in items) for k in r}
                rows.append(dict(mode=name,budget=1/div,category=label,t='',g='',unknown_p99='',**agg))
                if label=='pooled':
                    print(name,1/div,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'])
    save(ROOT/'role-scale.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
