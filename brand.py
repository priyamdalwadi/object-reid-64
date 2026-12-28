"""Train on product lookalikes, then match from images alone."""
from functools import lru_cache
from itertools import chain
from catalog_audit import catalog,groups,CATS,tokens,norm
from rotation import (BASE,ROOT,csv,np,datasets,matrix,logistic,score,shifts,
                      simulate,save,threadpool_limits)

STOP=set('xs s m l xl xxl small medium large extra size the a an and or in of for with to by'.split())


def metadata():
    pools=[g[:110] for g in groups()]
    rows=list(csv.DictReader((BASE/'final-eligible.csv').open()))
    for c in CATS:
        pools.append([r['spin'] for r in rows if r['category']==c and r['role']!='ref'][::4])
    data=catalog(chain(*pools))
    return [[data[k] for k in p] for p in pools]


def flags(pool,c):
    words=[{w for w in d['title']-d['brands']-tokens(norm(c))-STOP
            if not any(t.isnumeric() for t in w)} for d in pool]
    brand=np.zeros((len(pool),len(pool)),bool)
    close=np.zeros_like(brand)
    for i,a in enumerate(pool):
        for j,b in enumerate(pool):
            if i!=j and a['brand']&b['brand']:
                brand[i,j]=True
                x,y=words[i],words[j]
                close[i,j]=bool(a['color']&b['color'] or
                                (x and y and 2*len(x&y)>=len(x|y)))
    return brand,close


def sample(x,brand,close,mode):
    n=x.shape[1]
    assert brand.shape==(n,n)
    truth=np.eye(n,dtype=bool)
    w=np.ones((n,n))
    if mode=='brand':
        w[brand]=3
    if mode=='close':
        w[close]=5
    w[truth]=0
    w/=w.sum(1,keepdims=True)
    w[truth]=1
    return x.reshape(-1,6),truth.repeat(2,0).ravel(),w.repeat(2,0).ravel()/(4*n)


def exposures(n):
    i,j=np.indices((n,n))
    distance=np.minimum(abs(i-j),n-abs(i-j))
    unseen=np.minimum(distance,22)
    known=np.where(distance==0,0,22-unseen)
    counts=known.repeat(2,0)
    counts[2*np.arange(n)+np.arange(n)%2]+=unseen
    assert counts.sum()==n*(44*21+(n-22)*22)
    return counts,unseen


def cutoff(samples,limit):
    values,weights=map(np.concatenate,zip(*samples))
    ix=np.argsort(-values)
    pos=np.searchsorted(np.cumsum(weights[ix]),weights.sum()*limit-1e-12)
    return np.nextafter(float(values[ix[pos]]),np.inf)


def thresholds(parts):
    raw=[]
    conf=[]
    for s,mass in parts:
        count,_=exposures(s.shape[1])
        raw.append((s.ravel(),count.ravel()*(mass/count.sum())))
        top=np.vstack([np.sort(b,axis=1)[:,-2:] for _,_,_,b in shifts(s)])
        v=top[:,1]+.5*(top[:,1]-top[:,0])
        conf.append((v,np.full(len(v),mass/len(v))))
    return cutoff(raw,.002),cutoff(conf,.01)


def run():
    pools=metadata()
    panels=[(i,c,matrix(ref,d,z),*flags(pools[i],c)) for i,c,ref,d,z in datasets()]
    cats=sorted(set(r[1] for r in panels))
    mass={c:1/sum(r[1]==c for r in panels) for c in cats}
    rows=[]
    report=[]
    for mode in ['uniform','brand','close']:
        samples=[]
        for i,c,x,b,f in panels:
            v,y,w=sample(x,b,f,mode)
            samples.append((c,v,y,w*mass[c]))

        @lru_cache(None)
        def fit(omit):
            train=[s for c,*s in samples if c not in omit]
            return logistic(tuple(map(np.concatenate,zip(*train))),True)

        for outer in cats:
            t,h=thresholds([(score(x,fit(tuple(sorted([outer,c])))),mass[c])
                            for i,c,x,b,f in panels if c!=outer])
            for i,c,x,b,f in panels:
                if c!=outer:
                    continue
                s=score(x,fit((c,)))
                rr,_,_=simulate(s,i,c,t,h)
                for row,(g,u,_,a) in zip(rr,shifts(s)):
                    y,z=np.sort(a,axis=1)[:,-2:].T
                    ok=(z>y)&(z>=t)&(z+.5*(z-y)>=h)
                    same=b[u[:,None],g]
                    win=same[np.arange(len(u)),a.argmax(1)]
                    assert sum(ok)==row['unknown']
                    rows.append(dict(mode=mode,t=t,h=h,**row,brand_accept=int(sum(ok&win)),
                                     brand_candidates=int(same.sum()),candidates=same.size,
                                     brand_raw=int((same&(a>=t)).sum()),raw=int((a>=t).sum())))
        for scope in ['first','all']:
            block=[r for r in rows if r['mode']==mode and (scope=='all' or r['shift']==0)]
            for cat in cats+['pooled']:
                part=[r for r in block if cat=='pooled' or r['category']==cat]
                out=dict(mode=mode,scope=scope,category=cat,shifts=len(part),
                         passes=sum(r['correct']>=.85*r['known'] and r['unknown']<.01*r['absent']
                                    and r['false_pairs']<.01*r['pairs'] for r in part))
                for k in list(part[0])[6:]:
                    out[k]=sum(r[k] for r in part)
                report.append(out)
                if cat=='pooled':
                    print(mode,scope,[out[k] for k in ['correct','unknown','false_pairs','passes','brand_accept']],flush=True)
                    print('macro',[np.mean([r[k]/r[d] for r in report[-9:-1]]) for k,d in
                                   [('correct','known'),('unknown','absent'),('false_pairs','pairs')]])
    save(ROOT/'brand-shifts.csv',rows)
    save(ROOT/'brand-summary.csv',report)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
