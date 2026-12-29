"""Learn confidence on out-of-category training predictions."""
from sklearn.linear_model import LogisticRegression
from look_data import BASE,csv,read,subset,encoder
from lookalikes import (features,fit,np,StandardScaler,trials,audit,outcomes,
                        save,ROOT,threadpool_limits)


def build(x,scale,w,extra=False):
    n=x.shape[1]
    z=np.dstack([(x-scale.mean_)/scale.scale_,np.ones(x.shape[:2])])@w
    block=trials(z,n)
    _,_,(scores,idx,top,second,_,_,right)=outcomes(block,0.,0.)
    ids=(np.arange(n)[:,None]+np.arange(n))%n
    rows=np.repeat(2*ids,2,axis=1)+np.arange(2*n)%2
    winners=np.take_along_axis(ids,idx[:,:,-1],axis=1)
    assert np.array_equal(z[rows,winners],top)
    assert np.array_equal((rows[:,:44]//2==winners[:,:44])&(top[:,:44]>second[:,:44]),right)
    losers=np.sort(scores,axis=2)[:,:,:-1]
    design=np.dstack([top,top-second,losers.mean(2),losers.std(2),x[rows,winners]])
    y=np.zeros_like(top,bool)
    y[:,:44]=right
    assert design.shape==(n,2*n,19) and np.isfinite(design).all()
    if extra:
        ranks=np.argsort(scores,axis=2,kind='stable')
        cols=np.take_along_axis(ids,ranks[:,:,-1],axis=1)
        runner=np.take_along_axis(ids,ranks[:,:,-2],axis=1)
        assert np.array_equal(z[rows,runner],second)
        all_features=x[rows[:,:,None],ids[:,None,:22]]
        assert (all_features[:,:,:,-1]>0).all()
        leader=x[rows,cols]
        mean=(all_features.sum(2)-leader)/21
        design=np.dstack([design[:,:,:4],leader,leader-x[rows,runner],leader-mean])
    return block,design,y,rows//2


def crossfit(order,families,extra=False):
    d=read('opposite')
    def fetch(ix):
        return subset(d,(4*order[ix,:40].reshape(-1,1)+np.arange(4)).ravel())
    held={}
    for omitted in [[0,1,2],[3],[4],[5]]:
        keep=np.setdiff1d(np.arange(6),omitted)
        assert not set(families[keep,:40].ravel())&set(families[omitted,:40].ravel())
        train=fetch(keep)
        inputs=encoder(train)
        x=inputs(train)
        scale=StandardScaler().fit(x.reshape(-1,15))
        z=np.dstack([(x-scale.mean_)/scale.scale_,np.ones(x.shape[:2])])
        w,_=fit(z,'within',None)
        for i in omitted:
            _,design,y,ids=build(inputs(fetch([i])),scale,w,extra)
            assert (np.bincount(ids.ravel())==80).all()
            held[i]=design.reshape(-1,design.shape[2]),y.ravel()
    return tuple(map(np.concatenate,zip(*(held[i] for i in range(6)))))


def confidence(x,y,width):
    if not width:
        return lambda d:d[:,:,0]+.5*d[:,:,1]
    scaler=StandardScaler().fit(x[:,:width])
    model=LogisticRegression(C=1.,max_iter=2000,tol=1e-10)
    weights=120/np.bincount(y.astype(int))[y.astype(int)]
    assert np.isclose(weights.sum(),240)
    model.fit(scaler.transform(x[:,:width]),y,sample_weight=weights)
    assert model.n_iter_[0]<2000
    def predict(d):
        m=d[:,:,:width].reshape(-1,width)
        return model.decision_function(scaler.transform(m)).reshape(d.shape[:2])
    return predict


def gate(cal,predict):
    peaks=[]
    for _,d,_,ids in cal:
        scores=np.where(d[:,:,1]>0,predict(d),-np.inf)[:,44:]
        a=np.full(40,-np.inf)
        np.maximum.at(a,ids[:,44:],scores)
        assert (np.bincount(ids[:,44:].ravel())==36).all()
        peaks.extend(a)
    h=np.nextafter(np.sort(peaks)[-2],np.inf)
    assert (np.array(peaks)>=h).sum()<=1
    return h


def setup(extra=False):
    train,cal,test,fam,_,order=features(with_groups=True)
    x,y=crossfit(order,fam,extra)
    assert len(x)==19200
    print('correct training leaders',y.sum(),'of',len(x))
    model,=[r for r in csv.DictReader((BASE/'lookalikes-fit.csv').open()) if r['arm']=='within']
    scale=StandardScaler().fit(train.reshape(-1,15))
    w=np.array([float(model['w'+str(i)]) for i in range(16)])
    panels=lambda group:[build(v,scale,w,extra) for v in group]
    return x,y,float(model['t']),panels(cal),panels(test)


def evaluate(models,t,cal,test):
    prior={(int(r['panel']),r['scope']):r for r in csv.DictReader((BASE/'identity-gate.csv').open())
           if r['arm']=='within' and r['budget']=='1'}
    baseline={}
    rows=[]
    for arm,predict in models:
        h=gate(cal,predict)
        for i,(block,d,y,ids) in enumerate(test):
            raw=(d[:,:,0]>=t)&(d[:,:,1]>0)
            accept=raw&(predict(d)>=h)
            hits=(accept&y)[:,:44]
            errors=accept[:,44:]
            if arm=='original':
                baseline[i]=hits,errors
            ref,base=baseline[i]
            for scope,n in [('first',1),('all',42)]:
                row=prior[i,scope]
                control=audit(block[:n],'sum',t,float(row['threshold']))
                assert all(int(row[k])==v for k,v in control.items())
                hit=hits[:n]
                err=errors[:n]
                values=dict(correct=hit.sum(),wrong=(accept[:n,:44]&~hit).sum(),
                            unknown=err.sum(),ever=len(set(ids[:n,44:][err])),
                            plus=hit[:,::2].sum(),minus=hit[:,1::2].sum(),
                            rank=y[:n].sum(),ceiling=(raw&y)[:n].sum(),
                            false_pairs=control['false_pairs'])
                if arm=='original':
                    assert h==float(row['threshold'])
                    assert all(values[k]==v for k,v in control.items() if k in values)
                rows.append(dict(arm=arm,panel=i,scope=scope,h=h,**values,
                                 gain=(hits&~ref)[:n].sum(),loss=(~hits&ref)[:n].sum(),
                                 added=(errors&~base)[:n].sum(),removed=(~errors&base)[:n].sum()))
    return rows


if __name__=='__main__':
    with threadpool_limits(1):
        x,y,t,cal,test=setup()
        models=[(name,confidence(x,y,w)) for name,w in [('original',0),('gap',2),('losers',4),('winner',19)]]
        save(ROOT/'winner-trust.csv',evaluate(models,t,cal,test))
