"""Inner ID-based calibration and disjoint outer known/absent queries."""
from quarter_rich import source,subset,train,save,ROOT
from quarter_profile import train_model,pair_features,predict
from calibration import fit,stats,counts
from threadpoolctl import threadpool_limits
import numpy as np


def model(x,layout,hard):
    if layout=='linear':
        def feature(d):
            flat=lambda a:dict({k:v.reshape(-1,v.shape[-1]) for k,v in a.items()},ids=np.arange(len(a['lab'])))
            return pair_features(flat(x),flat(d),'low','lab')
        m=train_model(feature(x))
        return lambda d:predict(m,feature(d))
    method,mode=layout.split('-')
    return train(x,mode,hard,method=='robust')


def calibrate(pool,build):
    known,unknown=[],[]
    for valid in np.split(np.arange(96),4):
        f=build(subset(pool,np.setdiff1d(np.arange(96),valid)))
        s=f(subset(pool,valid))
        i=np.arange(24)
        q=2*i+i%2
        known.append(s[q[:,None],(i[:,None]+np.arange(22))%24])
        unknown.append(s[q[:,None],(i[:,None]+1+np.arange(22))%24])
    k,u=map(np.vstack,[known,unknown])
    return stats(k,0),stats(u,-1),np.concatenate([k[:,1:].ravel(),u.ravel()])


def panel(s):
    k=s[:44,:22]
    u=s[44:,:22]
    truth=np.arange(22).repeat(2)
    wrong=k[truth[:,None]!=np.arange(22)]
    return stats(k,truth),stats(u,-1),np.r_[wrong,u.ravel()]


def run(pool,method,tag):
    results=[]
    for fold,ix in enumerate(np.split(np.arange(128),4)):
        aux=subset(pool,np.setdiff1d(np.arange(128),ix))
        gates=calibrate(aux,method)
        data=panel(method(aux)(subset(pool,ix)))
        for rule in ['raw','joint']:
            cut,gap=fit(gates,rule)
            r=counts(data,rule,cut,gap)
            results.append(dict(**tag,fold=fold,rule=rule,cutoff=cut,gap=gap,
                                rank=int(data[0][-1].sum()),absent=20,**r))
    for rule in ['raw','joint']:
        a=[r for r in results if r['rule']==rule]
        print(tag,rule,*[sum(r[k] for r in a) for k in ['rank','correct','unknown','false_pairs']],flush=True)
    return results


if __name__=='__main__':
    with threadpool_limits(2):
        pool=source('fit')
        np.savez(ROOT/'fit-rich.npz',**pool)
        rows=[]
        for layout in ['linear']+[t+'-'+m for t in ['log','robust'] for m in ['base','short','quantiles']]:
            for hard in ([False] if layout=='linear' else [False,True]):
                rows+=run(pool,lambda x:model(x,layout,hard),dict(layout=layout,hard=hard))
        save(ROOT/'nested.csv',rows)
