"""Train one shared head using additional labeled category examples."""
from fixed_transfer import (coverage,split,read,subset,encoder,panel_fit,StandardScaler,
                            table,datasets,scores,evaluate,np,save,ROOT,threadpool_limits,csv)
from gate_limit import limit
from final_pack import check
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax,expit


def prepare(x,size):
    n,m,k=x.shape
    assert n==2*m and m%size==0
    idx=np.arange(n)//2
    valid=(idx[:,None]//size==np.arange(m)//size)&(idx[:,None]!=np.arange(m))
    return x[np.arange(n),idx],x[valid].reshape(n,size-1,k)


def fit(parts,share):
    def loss(w):
        value=.5*w[:-1]@w[:-1]/480
        grad=w.copy()/480
        grad[-1]=0
        for (pos,neg),mass in zip(parts,[1-share,share]):
            good=pos@w
            logits=neg@w
            z=logsumexp(logits,axis=1)-np.log(neg.shape[1])
            a=mass/(2*len(pos))
            value+=a*(np.logaddexp(0,-good).sum()+np.logaddexp(0,z).sum())
            g=softmax(logits,axis=1)*expit(z)[:,None]
            grad+=a*(neg.reshape(-1,len(w)).T@g.ravel()-pos.T@expit(-good))
        return value,grad
    center=np.linspace(-.1,.1,16)
    fd=np.array([(loss(center+d)[0]-loss(center-d)[0])/2e-6 for d in np.eye(16)*1e-6])
    diff=abs(fd-loss(center)[1]).max()
    res=minimize(loss,np.zeros(16),jac=True,method='L-BFGS-B',options=dict(ftol=1e-14,gtol=1e-9))
    grad=abs(res.jac).max()
    assert diff<1e-6 and res.success and grad<1e-5
    return res.x,dict(gradient=grad,diff=diff,iterations=res.nit)


def main():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    coverage(order,fam)
    with (ROOT/'fixed-coverage.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==8 and all(r['single']==r['n'] for r in rows)
    assert sum(r['role']=='ref' and r['n']=='12' for r in rows)==4
    assert sum(r['role']=='ref' for r in check())==192
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    inputs=encoder(train)
    x=inputs(train)
    scale=StandardScaler().fit(x.reshape(-1,15))
    def design(v):
        return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
    cal=[design(inputs(fetch(ix[40:80]))) for ix in order]
    test={}
    refs=[]
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat]=design(inputs(fetch(order[i,80:])))
    for i,cat,ref,d,_ in datasets():
        if i>=6:
            assert len(ref['lab'])==48
            refs.append(ref)
            test['extra',cat]=design(inputs(d))
    ref={k:np.concatenate([r[k] for r in refs]) for k in train}
    assert len(ref['lab'])==192
    parts=prepare(design(x),40),prepare(design(inputs(ref)),12)
    baseline,_=panel_fit(design(x),'smooth',np.arange(6))
    logs=[]
    out=[]
    for arm,share in [('base',0),('query',1/6),('panel',.4)]:
        w,diag=fit(parts,share)
        if arm=='base':
            assert abs(w-baseline).max()<1e-5
            w=baseline
        blocks=[scores(v@w,0) for v in cal]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        h=np.nextafter(max(c[:,44:].max() for _,_,c,_,_ in blocks),np.inf)
        t=np.nextafter(np.sort(p)[-824],np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        logs.append(dict(arm=arm,share=share,t=t,h=h,**diag,**{'w'+str(i):v for i,v in enumerate(w)}))
        for (group,cat),d in test.items():
            z=d@w
            block=scores(z,0)
            for n,row in zip([1,len(block[0])],evaluate(z,t,h)):
                result=dict(group=group,category=cat,arm=arm,t=t,h=h,**row,**limit(block,n,row))
                if arm=='base':
                    prior,=[r for r in table('gate-limit') if r['category']==cat and r['scope']==row['scope']]
                    assert all(str(result[k])==prior[k] for k in prior)
                    base,=[r for r in table('fixed-transfer') if r['category']==cat and
                           r['scope']==row['scope'] and r['arm']=='smooth' and r['group']==group]
                    assert float(base['t'])==t and float(base['h'])==h
                out.append(result)
    assert len(out)==60
    save(ROOT/'richer-training.csv',out)
    save(ROOT/'richer-training-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
