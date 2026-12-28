from functools import lru_cache
from adapt_reference import logistic,score
from rivals import (csv,BASE,np,ROOT,subset,read,truth,features,galleries,
                    NEW,save,threadpool_limits)
from cohort import pack,result,gates,center,panel
from distribution import encode
from record64 import normalize


def transformed(refs,enrollment,q,mode):
    m=center(subset(refs,slice(0,None,4)),.5)
    probes=q.copy()
    extra=0
    for k in ['low','sig']:
        x=refs[k]
        if mode=='common':
            m[k+'_mean']=x.mean(0)
        if mode in ('role','ridge'):
            m[k+'_mean']=x[::2].mean(0)
    blob=pack(m,enrollment,2)
    for k in ['low','sig']:
        if mode not in ('role','ridge'):
            continue
        a=refs[k][::2]
        b=refs[k][1::2]
        mu=m[k+'_mean']
        m[k+'_mean']=b.mean(0)
        extra+=mu.nbytes
        if mode=='ridge':
            target=normalize(normalize(a-mu).reshape(12,2,-1).mean(1)).repeat(2,axis=0)
            u=normalize(b-m[k+'_mean'])
            delta=np.linalg.solve(u@u.T+np.eye(len(u),dtype='f'),target-u)
            y=normalize(q[k]-m[k+'_mean'])
            probes[k]=normalize(y+(y@u.T)@delta)+m[k+'_mean']
            extra+=u.nbytes+delta.nbytes
    return m,blob,probes,extra


def inputs(mode):
    first=read('opposite')
    later=read('final-images')
    profiles=read('distribution')
    d={}
    offset=0
    for i,(c,refs,original,q) in enumerate(galleries()):
        if i<6:
            a=subset(panel(first,i,122),slice(88))
        else:
            a=subset(later,slice(offset,offset+88))
            offset+=136+NEW[c]
        # Pass only actual enrollment frames into the encoder.
        a={k:np.repeat(v[::2],2,axis=0) for k,v in a.items()}
        m,blob,b,extra=transformed(refs,a,q,mode)
        if mode=='legacy':
            assert blob==original
        z=profiles['arr_'+str(i)]
        assert (z[:,0]>0).all()
        probe=np.vstack([z[1:88:2],z[88:]])
        rec=encode(blob,z,'quantile')
        x=features(m,rec,b,probe,'quantile')[:,:,:6]
        d.setdefault(c,[]).append(x)
    print(mode,'extra bytes',extra)
    return d


def folds(data):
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
        return logistic(tuple(map(np.concatenate,zip(*examples))),True)

    def predict(cats,c):
        assert c not in cats
        scores=[score(x,fit(cats)) for x in data[c]]
        return [(s[:44],s[44:]) for s in scores]

    for c in data:
        tr=tuple(sorted(set(data)-{c}))
        inner=sum([predict(tuple(k for k in tr if k!=v),v) for v in tr],[])
        yield c,inner,predict(tr,c)


def run():
    rows=[]
    prior={(r['category'],float(r['h'])):r for r in csv.DictReader((BASE/'adapt-reference.csv').open())
           if r['mode']=='light'}
    for mode in ['legacy','common','role','ridge']:
        splits=list(folds(inputs(mode)))
        for h in [0,.5]:
            pools={'first_six':[],'last_four':[],'pooled':[]}
            for c,inner,ev in splits:
                t,g=gates(inner,h)
                r=result(ev,h,t,g)
                if mode=='legacy':
                    assert all(int(prior[c,h][k])==r[k] for k in r)
                rows.append(dict(mode=mode,h=h,category=c,t=t,g=g,**r))
                pools['last_four' if c in NEW else 'first_six'].append(r)
                pools['pooled'].append(r)
            for label,parts in pools.items():
                agg={k:sum(a[k] for a in parts) for k in r}
                rows.append(dict(mode=mode,h=h,category=label,t='',g='',**agg))
                if label=='pooled':
                    print(mode,h,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'])
    save(ROOT/'roles.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
