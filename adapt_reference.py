from itertools import combinations
from functools import lru_cache
from scipy.optimize import minimize
from scipy.special import expit
from rivals import (csv,BASE,np,ROOT,subset,read,panels,truth,features,galleries,
                    NEW,StandardScaler,LogisticRegression,save,threadpool_limits)
from cohort import pack,result,gates


def reference_set(d,quant):
    m=read('log-base')
    old={k:m[k+'_mean'] for k in ['low','sig']}
    pos=np.zeros((12,2,6))
    neg=[]
    for i,j in combinations(range(12),2):
        keep=np.delete(np.arange(12),[i,j])
        for k in old:
            m[k+'_mean']=.5*old[k]+.5*d[k][4*keep].mean(0)
        idx=np.r_[4*i:4*i+4,4*j:4*j+4]
        pair=subset(d,idx)
        signs=np.frombuffer(pack(m,pair,2),'u1').reshape(2,64)[:,:48]
        bands=quant[idx[::2]].reshape(2,2,16)
        assert (bands[:,:,0]>0).all()
        rec=np.hstack([signs,np.rint(bands.mean(1)).astype('u1')])
        assert rec.nbytes==128
        x=features(m,rec.tobytes(),subset(pair,slice(1,None,2)),quant[idx[1::2]],'quantile')[:,:,:6]
        pos[i]+=x[:2,0]/11
        pos[j]+=x[2:,1]/11
        neg.extend([x[:2,1],x[2:,0]])
    x=np.vstack([pos.reshape(24,6),np.vstack(neg)])
    y=np.arange(288)<24
    return x,y,np.where(y,.5,12/264)


def logistic(sample,weight24):
    x,y,w=sample
    w=w*((24 if weight24 else len(w))/w.sum())
    scaler=StandardScaler().fit(x,sample_weight=w)
    clf=LogisticRegression(max_iter=1000).fit(scaler.transform(x),y,sample_weight=w)
    coef=clf.coef_[0]/scaler.scale_
    return coef,clf.intercept_[0]-scaler.mean_@coef,scaler


def residual(global_fit,ref):
    coef,b,scale=global_fit
    x,y,w=ref
    a=x@coef+b
    z=scale.transform(x)
    def loss(v):
        s=a+z@v
        return w@(np.logaddexp(0,s)-y*s)+.5*v@v,z.T@(w*(expit(s)-y))+v
    opt=minimize(loss,np.zeros(6),jac=True,method='L-BFGS-B')
    assert opt.success
    delta=opt.x/scale.scale_
    return coef+delta,b-delta@scale.mean_,scale


def score(x,model):
    a,b,_=model
    return x@a+b


def evaluate(data,refs):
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
        s=tuple(map(np.concatenate,zip(*examples)))
        return logistic(s,False),logistic(s,True)

    @lru_cache(None)
    def predict(cats,c):
        assert c not in cats
        full,light=fit(cats)
        out=[]
        for x,r in zip(data[c],refs[c],strict=True):
            a=score(x,full)
            b=score(x,light)
            z=score(x,logistic(r,True))
            scores=[a,b,z,.75*b+.25*z,score(x,residual(full,r))]
            assert np.isfinite(scores).all()
            out.append([(s[:44],s[44:]) for s in scores])
        return out
    for c in data:
        tr=tuple(sorted(set(data)-{c}))
        inner=sum([predict(tuple(k for k in tr if k!=v),v) for v in tr],[])
        yield c,inner,predict(tr,c)


def run():
    quant=np.load(ROOT/'reference-quantiles.npy')
    refs={}
    for i,(c,r,_,_) in enumerate(galleries()):
        refs.setdefault(c,[]).append(reference_set(r,quant[i]))
    folds=list(evaluate(panels(),refs))
    out=[]
    old={(r['category'],float(r['h'])):r for r in csv.DictReader((BASE/'distribution.csv').open())
         if r['mode']=='quantile'}
    for j,name in enumerate(['full','light','local','blend','residual']):
        for h in [0,.5]:
            pools={'first_six':[],'last_four':[],'pooled':[]}
            for c,inner,ev in folds:
                t,g=gates([p[j] for p in inner],h)
                r=result([p[j] for p in ev],h,t,g)
                if j==0:
                    assert all(int(old[c,h][k])==r[k] for k in r)
                out.append(dict(mode=name,h=h,category=c,t=t,g=g,**r))
                pools['last_four' if c in NEW else 'first_six'].append(r)
                pools['pooled'].append(r)
            for label,parts in pools.items():
                agg={k:sum(a[k] for a in parts) for k in r}
                out.append(dict(mode=name,h=h,category=label,t='',g='',**agg))
                if label=='pooled':
                    print(name,h,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'])
    save(ROOT/'adapt-reference.csv',out)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
