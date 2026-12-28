from functools import lru_cache
from roles import (csv,BASE,np,ROOT,subset,read,truth,features,galleries,NEW,save,
                   threadpool_limits,logistic,score,encode,pack,panel)
from center import measurements,floor_for


def transformed(refs,enrollment,q,mode):
    assert mode=='role' and len(refs['low']) in (24,48)
    m=read('log-base')
    for k in ['low','sig']:
        m[k+'_mean']=refs[k][::2].mean(0)
    blob=pack(m,enrollment,2)
    for k in ['low','sig']:
        m[k+'_mean']=refs[k][1::2].mean(0)
    return m,blob,q,None

def datasets(n):
    first=read('opposite')
    later=read('final-images')
    profiles=read('distribution')
    quant=np.load(ROOT/'reference-quantiles.npy')
    data={}
    offset=0
    for i,(c,refs,_,q) in enumerate(galleries()):
        if i<6:
            a=subset(panel(first,i,122),slice(88))
        else:
            a=subset(later,slice(offset,offset+88))
            offset+=136+NEW[c]
        a={k:np.repeat(v[::2],2,axis=0) for k,v in a.items()}
        m,blob,q,_=transformed(subset(refs,slice(4*n)),a,q,'role')
        z=profiles['arr_'+str(i)]
        rec=encode(blob,z,'quantile')
        def channel(record,query,profile):
            return features(m,record,query,profile,'quantile')[:,:,:6]
        if n==6:
            cal=subset(refs,slice(24,None))
            y=quant[i,24:]
            side=subset(cal,slice(1,None,2))
            actual=channel(rec,side,y[1::2])
            _,refblob,_,_=transformed(subset(refs,slice(24)),cal,side,'role')
            signs=np.frombuffer(refblob,'u1').reshape(6,64)[:,:48]
            other=np.hstack([signs,np.rint(y[::2].reshape(6,2,16).mean(1)).astype('u1')])
            assert other.nbytes==384 and len(rec)==1408
            ref=channel(other.tobytes(),side,y[1::2])
            ref=ref[np.arange(6)!=np.arange(12)[:,None]//2].reshape(12,5,6)
        else:
            actual=ref=None
        x=channel(rec,q,np.vstack([z[1:88:2],z[88:]]))
        data.setdefault(c,[]).append((x,actual,ref))
    return data


def confidence(s,rule):
    a,b=np.sort(s,axis=1)[:,-2:].T
    return b+.5*(b-a) if rule=='sum' else b-a


def evaluate(data):
    @lru_cache(None)
    def fit(cats):
        rows=[]
        for c in cats:
            for x,_,_ in data[c]:
                y=truth(x)
                w=np.full(y.shape,.25/((len(x)-44)*22))
                w[:44]=.25/(44*21)
                w[y]=.5/44
                rows.append((x.reshape(-1,6),y.ravel(),w.ravel()/len(data[c])))
        return logistic(tuple(map(np.concatenate,zip(*rows))),True)

    def predict(cats,c,j,rule):
        assert c not in cats
        m=fit(cats)
        out=[]
        for panel_data in data[c]:
            offset=0.
            if j:
                v=confidence(score(panel_data[j],m),rule)
                offset=.5*np.median(v.reshape(6,2).max(1))
            s=score(panel_data[0],m)
            out.append((s[:44],s[44:],confidence(s,rule)-offset,offset))
        return out

    def folds(j,rule):
        for c in data:
            tr=tuple(sorted(set(data)-{c}))
            inner=sum([predict(tuple(k for k in tr if k!=v),v,j,rule) for v in tr],[])
            yield c,inner,predict(tr,c,j,rule)
    return folds


def summary(ev,t,g):
    k,u,p=measurements([(a,b) for a,b,_,_ in ev])
    ck=np.concatenate([z[:44] for _,_,z,_ in ev])
    cu=np.concatenate([z[44:] for _,_,z,_ in ev])
    accept=(k[0]>=t)&(k[1]>0)&(ck>=g)
    ok=accept&k[3]
    return dict(correct=int(sum(ok)),wrong=int(sum(accept&~k[3])),rank=int(sum(k[3])),
                both=int(ok.reshape(-1,2).all(1).sum()),plus=int(sum(ok[::2])),minus=int(sum(ok[1::2])),
                known=len(ok),unknown=int(sum((u[0]>=t)&(u[1]>0)&(cu>=g))),absent=len(cu),
                false_pairs=int(sum(p>=t)),pairs=len(p))


def run():
    previous={r['category']:r for r in csv.DictReader((BASE/'roles.csv').open())
              if r['mode']=='role' and r['h']=='0.5'}
    rows=[]
    for n in (12,6):
        fold=evaluate(datasets(n))
        for j in ([0] if n==12 else [0,1,2]):
            for rule in ['sum','gap']:
                meta=dict(center=n,source=['none','gallery','support'][j],rule=rule)
                pools={'first_six':[],'last_four':[],'pooled':[]}
                for c,inner,ev in fold(j,rule):
                    _,_,p=measurements([(a,b) for a,b,_,_ in inner])
                    u=np.concatenate([z[44:] for _,_,z,_ in inner])
                    t=floor_for(p,(len(p)+4)//5)
                    g=floor_for(u,len(u))
                    r=summary(ev,t,g)
                    if n==12 and rule=='sum':
                        assert all(int(previous[c][key])==v for key,v in r.items())
                    offsets=' '.join(str(z[3]) for z in ev)
                    rows.append(dict(**meta,category=c,t=t,g=g,offsets=offsets,**r))
                    pools['last_four' if c in NEW else 'first_six'].append(r)
                    pools['pooled'].append(r)
                for label,items in pools.items():
                    agg={k:sum(a[k] for a in items) for k in r}
                    rows.append(dict(**meta,category=label,t='',g='',offsets='',**agg))
                    if label=='pooled':
                        print(n,j,rule,agg['correct'],agg['unknown'],agg['false_pairs'],agg['rank'])
    save(ROOT/'setup-probes.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
