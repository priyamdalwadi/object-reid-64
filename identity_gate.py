"""Worst unfamiliar exposure per development calibration identity."""
from lookalikes import (features,np,StandardScaler,calibrate,trials,audit,outcomes,
                        save,ROOT,threadpool_limits)
from look_data import BASE,csv


def maximum(group):
    scores=np.full(40,-np.inf)
    exposures=np.zeros(40,int)
    for _,b,_,ids in group:
        top=np.sort(b,axis=1)
        gap=top[:,-1]-top[:,-2]
        confidence=np.where(gap>0,top[:,-1]+.5*gap,-np.inf)
        scores[ids]=np.maximum(scores[ids],confidence.reshape(-1,2).max(1))
        exposures[ids]+=1
    assert (exposures==18).all()
    return scores


def main():
    train,cal,test,families=features()
    scale=StandardScaler().fit(train.reshape(-1,15))
    prior={(d['arm'],int(d['panel']),d['scope']):d for d in csv.DictReader(
           (BASE/'lookalikes.csv').open())}
    rows=[]
    for model in csv.DictReader((BASE/'lookalikes-fit.csv').open()):
        arm=model['arm']
        w=np.array([float(model['w'+str(i)]) for i in range(16)])
        def score(x):
            return np.dstack([(x-scale.mean_)/scale.scale_,np.ones(x.shape[:2])])@w
        groups=[trials(score(x),40) for x in cal]
        t,h=calibrate(groups)
        assert (t,h)==(float(model['t']),float(model['h']))
        maxima=np.sort(np.concatenate([maximum(g) for g in groups]))
        gates=[('original',h)]+[(str(k),np.nextafter(maxima[-1-k],np.inf)) for k in [2,1,0]]
        for i,x in enumerate(test):
            block=trials(score(x),42)
            prev=None
            for budget,b in gates:
                hit,err,info=outcomes(block,t,b)
                if budget=='original':
                    ref,base=hit,err
                else:
                    assert (maxima>=b).sum()<=int(budget)
                    if prev is not None:
                        assert not (info[5]&~prev).any()
                    prev=info[5]
                for scope,n in [('first',1),('all',42)]:
                    d=audit(block[:n],'sum',t,b)
                    if budget=='original':
                        assert all(int(prior[arm,i,scope][k])==v for k,v in d.items())
                    shift,idx=np.nonzero(err[:n])
                    sources=(shift+22+idx//2)%42
                    targets=(shift+info[1][shift,44+idx,-1])%42
                    assert len(set(sources))==d['ever'] and len(sources)==d['unknown']
                    d.update(lost=(ref&~hit)[:n].sum(),gained=(hit&~ref)[:n].sum(),
                             removed=(base&~err)[:n].sum(),added=(err&~base)[:n].sum(),
                             ordered=len(set(zip(sources,targets))),
                             families=len(set(families[i,80+sources])))
                    rows.append(dict(arm=arm,panel=i,scope=scope,budget=budget,
                                     threshold=b,affected=(maxima>=b).sum(),**d))
    assert len(rows)==192
    save(ROOT/'identity-gate.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
