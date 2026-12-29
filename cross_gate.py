"""Run from CameraLab after probe_gallery."""
from probe_gallery import samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits
from probe_interaction import training
from look_data import split
from sklearn.linear_model import LogisticRegression


def deletion(source,target,ids,center):
    x,w,mu,sd=training(source,target)
    y=np.vstack([v[2]['cyclic'] for v in source+target])
    x=x-mu
    x[:,0]/=sd
    a=np.column_stack([x,np.ones(len(x))])
    gram=(a.T*w)@a+.1*np.eye(a.shape[1])
    gram[-1,-1]-=.1
    rhs=(a.T*w)@y
    pred=a@np.linalg.solve(gram,rhs)
    out=np.empty_like(y)
    influence=np.linalg.solve(gram,a.T*w)
    counts=np.unique(ids,return_counts=True)[1]
    assert set(counts)=={2,4,8} and len(ids)==len(a)
    for j,group in enumerate(np.unique(ids)):
        i=np.flatnonzero(ids==group)
        shrink=np.eye(len(i))-a[i]@influence[:,i]
        out[i]=y[i]-np.linalg.solve(shrink,y[i]-pred[i])
        if group in [ids[0],ids[504]] or len(i)==4:
            keep=ids!=group
            g=(a[keep].T*w[keep])@a[keep]+.1*np.eye(a.shape[1])
            g[-1,-1]-=.1
            direct=a[i]@np.linalg.solve(g,(a[keep].T*w[keep])@y[keep])
            assert np.allclose(direct,out[i],atol=1e-8,rtol=0)
    return out-center,pred-center


def features(v,shift):
    (s,_,c,right,probe),x,_=v
    idx=2*probe+np.arange(len(x))%2
    top=s.max(2)
    gap=top-np.partition(s,-2,axis=2)[:,:,-2]
    assert np.array_equal(gap==0,~np.isfinite(c))
    z=np.stack([top-shift[idx,0],np.where(gap==0,0,c)-shift[idx,1],gap],axis=2)
    aspect=x[idx,:1]
    return np.concatenate([z,aspect,z*aspect],axis=2),idx


def train(source,target,ids,center,mu,coef,fold,checks):
    out,full=deletion(source,target,ids,center)
    a,b,weights,roles=[],[],[],[]
    start=0
    for j,v in enumerate(source+target):
        size=len(v[1])
        sl=slice(start,start+size)
        assert np.allclose(full[sl],(v[1]-mu)@coef,atol=1e-8,rtol=0)
        z,idx=features(v,out[sl])
        start+=size
        truth=np.zeros(idx.shape,bool)
        truth[:,:44]=v[0][3]
        w=np.broadcast_to(np.where(np.arange(size)<44,.5/22,.5/(size//2-22)),idx.shape)
        assert np.allclose(np.bincount(idx.ravel(),weights=w.ravel()),1)
        a.append(z.reshape(-1,7))
        b.append(truth.ravel())
        weights.append(w.ravel())
        roles.append(np.full(truth.size,j>=len(source)))
    x,t,w,r=np.vstack(a),np.concatenate(b),np.concatenate(weights),np.concatenate(roles)
    assert start==len(out) and np.isclose(w[~r].sum(),504) and np.isclose(w[r].sum(),start-504)
    configs={'cyclic':np.array([0,1,0,0,0,0,0.])}
    for name,fraction in [('original',0),('opposite',1),('mixed',.5)]:
        freq=w*252*np.where(r,fraction/w[r].sum(),(1-fraction)/w[~r].sum())
        assert np.isclose(freq.sum(),252)
        m=np.average(x,axis=0,weights=freq)
        sd=np.sqrt(np.average((x-m)**2,axis=0,weights=freq))
        for width in [3,7]:
            arm=f'{name}_{width}'
            design=((x-m)/sd)[:,:width]
            clf=LogisticRegression(C=1.,max_iter=500,tol=1e-10).fit(design,t,sample_weight=freq)
            assert clf.n_iter_[0]<500
            beta=np.zeros(7)
            beta[:width]=clf.coef_[0]/sd[:width]
            assert np.allclose((x-m)@beta+clf.intercept_[0],clf.decision_function(design))
            configs[arm]=beta
            checks.append(dict(fold=fold,arm=arm,niter=clf.n_iter_[0],
                               **{f'b{i}':k for i,k in enumerate(beta)}))
    return configs


def run():
    prefix,control,prior='cross-gate','cyclic','probe-gallery'
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        configs=train(source,target,ids,center,mu,maps['both'],fold,checks)
        before={}
        for arm,beta in configs.items():
            def adjust(v):
                (s,m,c,right,probe),x,y=v
                shift=(x-mu)@maps['both']
                z,idx=features(v,shift)
                raw=s-shift[idx,0,None]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                return raw,m,np.where(np.isfinite(c),z@beta,-np.inf),right,probe
            tests={k:adjust(v) for k,v in panels.items()}
            gs.observe(fold,arm,list(map(adjust,cal)),tests)
            gate=gs.audit[-2]
            for k,(s,m,c,right,probe) in tests.items():
                idx=2*probe+np.arange(probe.shape[1])%2
                thin=panels[k][1][idx,0]<np.log(.5)
                ok=(s.max(2)>=gate['t'])&(c>=gate['h'])

                hit=ok[:,:44]&right
                err=ok[:,44:]
                blob=panels[k][2]['blob']
                if arm==control:
                    before[k]=hit,err,blob,s
                oldhit,olderr,old,raw=before[k]
                assert old==blob and len(blob)==64*len(s) and np.array_equal(raw,s)
                for h in [0,1]:
                    a,b=thin[:,:44]==h,thin[:,44:]==h
                    logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h,
                        known=a.sum(),absent=b.sum(),
                        correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                        unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
    save(ROOT/f'{prefix}-fit.csv',checks)
    old=[r for r in table(prior) if r['arm']==control]
    new=[r for r in gs.rows if r['arm']==control]
    assert len(old)==len(new)==64
    assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items() if k!='arm')
    assert len(gs.rows)==64*len(configs) and len(gs.audit)==4*len(configs)
    for a in gs.audit:
        if a['role']=='hindsight':
            rows=[r for r in gs.rows if r['scope']=='all' and r['fold']==a['fold'] and r['arm']==a['arm']]
            def total(key):
                return sum(r[key] for r in rows)
            assert all(total(k)==a[k] for k in ['known','absent','pairs'])
            if total('unknown')<=a['budget'] and total('false_pairs')<=a['cap']:
                assert total('correct')<=a['correct']
    save(ROOT/f'{prefix}.csv',gs.rows)
    save(ROOT/f'{prefix}-audit.csv',gs.audit)
    save(ROOT/f'{prefix}-paired.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
