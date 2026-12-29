"""Same-panel reference normalization using training-only families."""
from identity_gate import (np,BASE,ROOT,csv,features,StandardScaler,calibrate,maximum,
                           trials,audit,outcomes,threadpool_limits,save)


def panels():
    train,cal,test,fam,fetch,order=features(with_groups=True)
    scale=StandardScaler().fit(train.reshape(-1,15))
    model,=[r for r in csv.DictReader((BASE/'lookalikes-fit.csv').open()) if r['arm']=='within']
    w=np.array([float(model['w'+str(i)]) for i in range(16)])
    def score(x):
        return np.dstack([(x-scale.mean_)/scale.scale_,np.ones(x.shape[:2])])@w
    for i,(indices,family) in enumerate(zip(order,fam)):
        ref=np.sort(np.unique(family[:40],return_index=True)[1])[:12]
        assert len(ref)==12 and not set(family[ref])&set(fam[:,40:].ravel())
        for split,ids,raw in [('cal',indices[40:80],cal[i]),('test',indices[80:],test[i])]:
            z=score(fetch(np.r_[indices[ref],ids]))
            a=score(raw)
            assert np.isfinite(z).all() and np.max(abs(z[24:,12:]-a))<1e-6
            panel=z[:24,:12][np.arange(24)[:,None]//2!=np.arange(12)]
            assert panel.shape==(264,)
            yield i,split,a,panel,z[24:,:12],z[:24,12:]


def norms(data,log):
    i,split,x,p,q,c=data
    def standard(name,v,axis):
        sd=v.std(axis=axis,keepdims=True)
        log.append(dict(panel=i,split=split,source=name,count=sd.size,floor=(sd<1).sum(),
                        min_sd=sd.min(),max_sd=sd.max(),mean_sd=sd.mean()))
        return (x-v.mean(axis=axis,keepdims=True))/sd.clip(1)
    a,b,d=standard('panel',p,None),standard('query',q,1),standard('candidate',c,0)
    return dict(raw=x,panel=a,query=b,candidate=d,symmetric=.5*(b+d))


def evaluate(data,prior):
    rows=[]
    baseline={}
    for arm in data[0,'cal']:
        blocks=[trials(data[i,'cal'][arm],40) for i in range(6)]
        t=calibrate(blocks)[0]
        maxima=np.concatenate([maximum(b) for b in blocks])
        h=np.nextafter(np.sort(maxima)[-2],np.inf)
        assert (maxima>=h).sum()<=1
        for i in range(6):
            block=trials(data[i,'test'][arm],42)
            hit,err,info=outcomes(block,t,h)
            winner=np.where(info[2]>info[3],info[1][:,:,-1],-1)
            if arm=='raw':
                baseline[i]=hit,err,winner
            ref,base,lead=baseline[i]
            if arm in ('query','panel'):
                assert np.array_equal(lead,winner)
            for scope,n in [('first',1),('all',42)]:
                d=audit(block[:n],'sum',t,h)
                if arm=='raw':
                    row=prior[i,scope]
                    assert h==float(row['threshold']) and t==-0.030197592284153526
                    assert all(int(row[k])==v for k,v in d.items())
                d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                         added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum(),
                         changed=(winner[:n]!=lead[:n]).sum())
                rows.append(dict(arm=arm,panel=i,scope=scope,t=t,h=h,**d))
    return rows


def study(transform,stem):
    prior={(int(r['panel']),r['scope']):r for r in csv.DictReader((BASE/'identity-gate.csv').open())
           if r['arm']=='within' and r['budget']=='1'}
    log=[]
    data={d[:2]:transform(d,log) for d in panels()}
    rows=evaluate(data,prior)
    save(ROOT/(stem+'.csv'),rows)
    if log:
        save(ROOT/(stem+'-support.csv'),log)


if __name__=='__main__':
    with threadpool_limits(1):
        study(norms,'panel-norm')
