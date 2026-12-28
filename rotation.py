from collections import Counter
from roles import (np,BASE,ROOT,NEW,read,galleries,subset,panel,transformed,
                   result,gates,save,csv,threadpool_limits,inputs,folds,features,
                   logistic,score,truth)


def datasets():
    old=read('opposite')
    known=read('final-images')
    quant=read('distribution')
    missing=read('rotate-neural')
    fill=np.load(ROOT/'rotate-profile.npy')
    pos=off=ptr=0
    for i,(c,refs,_,q) in enumerate(galleries()):
        n=len(q['low'])-22
        unk=np.arange(22,n)
        prior=np.r_[np.arange(88),unk*4+1+2*(unk%2)]
        todo=np.setdiff1d(np.arange(4*n),prior)
        z=np.empty((4*n,16),'u1')
        z[prior]=quant['arr_'+str(i)]
        z[todo]=fill[pos:pos+len(todo)]
        pos+=len(todo)
        if i<6:
            data=subset(panel(old,i,122),slice(n*4))
        else:
            data={}
            for k in q:
                v=np.empty((4*n,q[k].shape[1]),q[k].dtype)
                v[prior]=known[k][off:off+len(prior)]
                v[todo]=missing[k][ptr:ptr+len(todo)]
                data[k]=v
            off+=len(prior)+48
            ptr+=len(todo)
        for k,v in data.items():
            assert np.array_equal(v[np.r_[np.arange(1,88,2),prior[88:]]],q[k])
        yield i,c,refs,data,z
    assert pos==len(fill) and ptr==len(missing['low']) and off==len(known['low'])


def matrix(refs,d,z):
    a={k:np.repeat(v[::2],2,axis=0) for k,v in d.items()}
    m,base,q,_=transformed(refs,a,subset(d,slice(1,None,2)),'role')
    signs=np.frombuffer(base,'u1').reshape(-1,64)[:,:48]
    assert (z[:,0]>0).all()
    hist=np.rint(z[::2].reshape(-1,2,16).mean(1)).astype('u1')
    rec=np.hstack([signs,hist]).tobytes()
    assert len(rec)==len(signs)*64
    return features(m,rec,q,z[1::2],'quantile')[:,:,:6]


def model(train,omit):
    samples=[]
    for c in sorted(set(train)-{omit}):
        for x in train[c]:
            y=truth(x)
            w=np.full(y.shape,.25/((len(x)-44)*22))
            w[:44]=.25/(44*21)
            w[y]=.5/44
            samples.append((x.reshape(-1,6),y.ravel(),w.ravel()/len(train[c])))
    return logistic(tuple(map(np.concatenate,zip(*samples))),True)


def shifts(s):
    n=s.shape[1]
    for j in range(n):
        ids=(j+np.arange(n))%n
        g=ids[:22]
        u=ids[22:]
        a=s[(2*g[:,None]+[0,1]).ravel()][:,g]
        b=s[2*u+u%2][:,g]
        yield g,u,a,b


def simulate(s,i,c,t,h):
    n=s.shape[1]
    good=np.zeros((n,2),int)
    margins=[[] for _ in range(n)]
    raw=np.zeros(n,int)
    misses=np.zeros(n,int)
    captured=Counter()
    exposures=Counter()
    rows=[]
    for j,(g,u,a,b) in enumerate(shifts(s)):
        r=result([(a,b)],.5,t,h)
        rows.append(dict(panel=i,category=c,shift=j,**r))
        all_scores=np.vstack([a,b])
        y,x=np.sort(all_scores,axis=1)[:,-2:].T
        win=g[all_scores.argmax(1)]
        ok=(x>y)&(x>=t)&(x+.5*(x-y)>=h)
        right=win[:44]==g.repeat(2)
        good[g]+=(right&ok[:44]).reshape(22,2)
        raw[g]+=(right&(x[:44]<t)).reshape(22,2).sum(1)
        misses[g]+=(~right).reshape(22,2).sum(1)
        for k,v in zip(g,(x[:44]-y[:44]).reshape(22,2)):
            margins[k].extend(v)
        assert sum(ok[44:])==r['unknown'] and sum(right&ok[:44])==r['correct']
        captured.update(zip(u[ok[44:]],win[44:][ok[44:]]))
        exposures.update(u)
    ids=[]
    for k in range(n):
        assert exposures[k]==n-22 and len(margins[k])==44
        hits=sum(good[k])
        ids.append(dict(panel=i,category=c,index=k,correct=hits,plus=good[k,0],minus=good[k,1],
                        rank_miss=misses[k],raw_reject=raw[k],gate_reject=44-hits-misses[k]-raw[k],
                        median_gap=np.median(margins[k]),absent=n-22,
                        unknown=sum(v for (a,b),v in captured.items() if a==k),
                        attracted=len({a for a,b in captured if b==k}),possible=n-1))
    pairs=[dict(panel=i,category=c,absent=a,winner=b,count=v) for (a,b),v in captured.items()]
    return rows,ids,pairs


def summarize(label,rows):
    rates=np.array([[r['correct']/44,r['unknown']/r['absent'],r['false_pairs']/r['pairs']] for r in rows])
    passed=(rates[:,0]>=.85)&(rates[:,1]<.01)&(rates[:,2]<.01)
    summary=dict(group=label,shifts=len(rows),passed=int(sum(passed)))
    for j,key in enumerate(['hit','unknown','pair']):
        v=rates[:,j]
        for level in [0,10,50,90,100]:
            summary[f'{key}_p{level}']=float(np.percentile(v,level))
        summary[key+'_mean']=float(v.mean())
        summary[key+'_first_percentile']=float(np.mean([np.mean(v<=x) for x,r in zip(v,rows) if r['shift']==0]))
    return summary


def run():
    train=inputs('role')
    cuts={c:gates(inner,.5) for c,inner,ev in folds(train)}
    all_rows,ids,pairs=[],[],[]
    for i,c,refs,d,z in datasets():
        s=score(matrix(refs,d,z),model(train,c))
        r,o,p=simulate(s,i,c,*cuts[c])
        all_rows.extend(r)
        ids.extend(o)
        pairs.extend(p)
    assert len(all_rows)==len(ids)==1047
    prior={r['category']:r for r in csv.DictReader((BASE/'roles.csv').open())
           if r['mode']=='role' and r['h']=='0.5'}
    summary=[]
    for c in train:
        rows=[r for r in all_rows if r['category']==c]
        initial=[r for r in rows if r['shift']==0]
        assert all(sum(r[k] for r in initial)==int(prior[c][k]) for k in rows[0] if k not in ['panel','category','shift'])
        summary.append(summarize(c,rows))
    for i in range(10):
        summary.append(summarize('panel'+str(i),[r for r in all_rows if r['panel']==i]))
    summary.append(summarize('all',all_rows))
    for k in ['correct','known','unknown','absent','false_pairs','pairs','rank']:
        print(k,sum(r[k] for r in all_rows))
    print('passes',summary[-1]['passed'],'pair types',len(pairs))
    for tag,p in [('category',summary[:8]),('panel',summary[8:18])]:
        print(tag,[np.mean([r[k+'_mean'] for r in p]) for k in ['hit','unknown','pair']])
    for name,rows in [('rotation',all_rows),('rotation-ids',ids),('rotation-pairs',pairs),('rotation-summary',summary)]:
        save(ROOT/(name+'.csv'),rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
