"""Negative mining on fixed 64-byte two-view ABO records."""
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,softmax
from sklearn.preprocessing import StandardScaler
from look_data import features,np
from query_warp import trials,audit,measurements,outcomes,save,ROOT,threadpool_limits


def fit(x,arm,within):
    n,m,k=x.shape
    truth=np.arange(n)//2
    valid=np.arange(m)!=truth[:,None]
    if arm!='mixed':
        valid&=truth[:,None]//40==np.arange(m)//40
    pos=x[np.arange(n),truth]
    neg=x[valid].reshape(n,-1,k)
    if arm=='hard4':
        order=np.argsort(-(neg@within),kind='stable')[:,:4]
        neg=neg[np.arange(n)[:,None],order]
    a=neg.reshape(-1,k)
    def loss(w):
        good=pos@w
        logits=(a@w).reshape(n,-1)
        if arm=='smooth':
            z=logsumexp(logits,axis=1)-np.log(logits.shape[1])
            g=softmax(logits,axis=1)*expit(z)[:,None]/n
        else:
            z=logits
            g=expit(z)/z.size
        value=(np.logaddexp(0,-good).mean()+np.logaddexp(0,z).mean())/2
        grad=(a.T@g.ravel()-pos.T@expit(-good)/n)/2
        grad[:-1]+=w[:-1]/n
        return value+.5*w[:-1]@w[:-1]/n,grad
    probe=np.linspace(-.1,.1,k)
    eps=np.eye(k)*1e-6
    fd=np.array([(loss(probe+v)[0]-loss(probe-v)[0])/2e-6 for v in eps])
    diff=abs(fd-loss(probe)[1]).max()
    res=minimize(loss,np.zeros(k),jac=True,method='L-BFGS-B',options=dict(ftol=1e-14,gtol=1e-9))
    grad=abs(res.jac).max()
    assert diff<1e-6 and res.success and grad<1e-5,(diff,res.message,grad)
    return res.x,dict(negatives=neg.shape[1],iterations=res.nit,gradient=grad,check=diff)


def calibrate(groups):
    block=sum(groups,[])
    _,u,p=measurements([b[:2] for b in block])
    assert len(p)==411840 and len(u[0])==8640
    def cut(values,limit):
        threshold=np.nextafter(np.sort(values)[-1-limit],np.inf)
        assert (values>=threshold).sum()<=limit
        return threshold
    return cut(p,len(p)*4//1000),cut(u[0]+.5*u[1],len(u[0])*85//10000)


def main():
    train,cal,test,families=features()
    scale=StandardScaler().fit(train.reshape(-1,15))
    def design(x):
        return np.dstack([(x-scale.mean_)/scale.scale_,np.ones(x.shape[:2])])
    train=design(train)
    rows,logs,baseline=[],[],{}
    within=None
    for arm in ['mixed','within','hard4','smooth']:
        w,log=fit(train,arm,within)
        if arm=='within':
            within=w
        t,h=calibrate([trials(design(v)@w,40) for v in cal])
        logs.append(dict(arm=arm,t=t,h=h,**log,**{f'w{i}':v for i,v in enumerate(w)}))
        for i,v in enumerate(test):
            block=trials(design(v)@w,42)
            hit,err,info=outcomes(block,t,h)
            if arm=='mixed':
                baseline[i]=hit,err
            ref,base=baseline[i]
            ids=(np.arange(42)[:,None]+np.arange(42))%42
            fam=families[i,80:][ids]
            family=(np.repeat(fam,2,axis=1)[:,:,None]==fam[:,None,:22])
            family&=np.arange(84)[None,:,None]//2!=np.arange(22)
            for scope,n in [('first',1),('all',42)]:
                d=audit(block[:n],'sum',t,h)
                assert (d['known'],d['absent'],d['pairs'])==(44*n,40*n,1804*n)
                assert d['correct']==hit[:n].sum() and d['unknown']==err[:n].sum()
                d.update(gain=(hit&~ref)[:n].sum(),loss=(~hit&ref)[:n].sum(),
                         added=(err&~base)[:n].sum(),removed=(~err&base)[:n].sum(),
                         family_pairs=family[:n].sum(),family_false=(family[:n]&(info[0][:n]>=t)).sum())
                rows.append(dict(arm=arm,panel=i,scope=scope,**d))
        print(arm,[sum(d[k] for d in rows[-12:] if d['scope']=='all')
                   for k in ['correct','unknown','false_pairs']],flush=True)
    save(ROOT/'lookalikes.csv',rows)
    save(ROOT/'lookalikes-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
