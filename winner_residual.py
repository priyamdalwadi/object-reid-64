"""Run from CameraLab after cross_gate."""
from cross_gate import (samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits,
                        split,deletion,features)
from scipy.special import expit
from scipy.optimize import minimize


class Winner:
    def fit(self,*args):
        pass

    def add(self,entry,d,a,b,*args):
        (s,m,c,right,probe),x,y=entry
        idx=2*probe+np.arange(len(x))%2
        win=(np.arange(len(s))[:,None]+s.argmax(2))%len(s)
        assert np.array_equal(y['raw'][idx,win],s.max(2))
        y['win']=win
        y['pair']=np.concatenate([a[idx,win],b[idx,win]],axis=-1)
        assert np.isfinite(c).all()


def inputs(v,delta):
    z,idx=features(v,delta)
    return np.concatenate([z[:,:,[1,0,2,3]],v[2]['pair']],axis=2),idx


def solve(x,truth,w,offset):
    def loss(a):
        logits=x@a[:-1]+a[-1]+offset
        residual=w*(expit(logits)-truth)
        cost=w@(np.logaddexp(0,logits)-truth*logits)+.5*(a[:-1]@a[:-1])
        return cost,np.r_[x.T@residual+a[:-1],residual.sum()]
    initial=np.zeros(x.shape[1]+1)
    for direction in np.random.default_rng(2026).normal(size=(4,len(initial))):
        fd=(loss(initial+1e-6*direction)[0]-loss(initial-1e-6*direction)[0])/2e-6
        assert abs(fd-loss(initial)[1]@direction)<1e-5
    result=minimize(loss,initial,jac=True,method='L-BFGS-B',
                    options=dict(maxiter=500,gtol=1e-9,ftol=1e-14))
    if not result.success and str(result.message).startswith('ABNORMAL'):
        # Repeat from the same initialization with more line search trials.
        result=minimize(loss,initial,jac=True,method='L-BFGS-B',
                        options=dict(maxiter=500,gtol=1e-9,ftol=1e-14,maxls=100))
    grad=abs(result.jac).max()
    assert result.success and grad<1e-5,(result.message,grad)
    return result.x,grad,result.nit


def train(source,target,ids,center,mu,coef,fold,checks,spins,mined):
    out,full=deletion(source,target,ids,center)
    a,b,weights,roles=[],[],[],[]
    pairs=[]
    start=0
    for j,v in enumerate(source+target):
        size=len(v[1])
        sl=slice(start,start+size)
        assert np.allclose(full[sl],(v[1]-mu)@coef,atol=1e-8,rtol=0)
        z,idx=inputs(v,out[sl])
        products=spins[sl]
        pairs.append((products[idx]*1000+products[2*v[2]['win']]).ravel())
        start+=size
        truth=np.zeros(idx.shape,bool)
        truth[:,:44]=v[0][3]
        w=np.broadcast_to(np.where(np.arange(size)<44,.5/22,.5/(size//2-22)),idx.shape)
        assert np.allclose(np.bincount(idx.ravel(),weights=w.ravel()),1)
        a.append(z.reshape(-1,34))
        b.append(truth.ravel())
        weights.append(w.ravel())
        roles.append(np.full(truth.size,j>=len(source)))
    x,t,w,r=np.vstack(a),np.concatenate(b),np.concatenate(weights),np.concatenate(roles)
    assert start==len(out) and np.isclose(w[~r].sum(),504) and np.isclose(w[r].sum(),start-504)
    codes=np.concatenate(pairs)
    assert np.array_equal(codes//1000==codes%1000,t)
    w=w*126/np.where(r,w[r].sum(),w[~r].sum())
    focus=w.copy()
    for role in [0,1]:
        neg=np.flatnonzero((r==role)&~t)
        order=neg[np.argsort(-x[neg,0],kind='stable')]
        total=w[neg].sum()
        cut=x[order[np.searchsorted(w[order].cumsum(),.05*total)],0]
        hard=neg[x[neg,0]>=cut]
        easy=neg[x[neg,0]<cut]
        assert len(easy) and w[hard].sum()>=.05*total-1e-8
        for index in [hard,easy]:
            focus[index]*=.5*total/w[index].sum()
        assert np.isclose(focus[neg].sum(),total)
        mined.append(dict(fold=fold,role=role,negative=len(neg),hard=len(hard),
            source=len(set(codes[hard]//1000)),winner=len(set(codes[hard]%1000)),
            pairs=len(set(codes[hard])),fraction=w[hard].sum()/total,cut=cut))
    assert np.allclose(w[t],focus[t]) and np.isclose(focus.sum(),252)
    offset,x=x[:,0],x[:,1:]
    m=np.average(x,axis=0,weights=w)
    sd=np.sqrt(np.average((x-m)**2,axis=0,weights=w))
    sd[sd<1e-12]=1
    configs={'cyclic':np.zeros(33)}
    for width in [2,33]:
        design=((x-m)/sd)[:,:width].copy()
        for name,freq in [('all',w),('hard',focus)]:
            arm=f'{name}{width}'
            a,grad,nit=solve(design,t,freq,offset)
            beta=np.zeros(33)
            beta[:width]=a[:-1]/sd[:width]
            assert np.allclose(design@a[:-1],(x-m)@beta)
            configs[arm]=beta
            checks.append(dict(fold=fold,arm=arm,gradient=grad,iterations=nit,
                               intercept=a[-1]-m@beta,norm=np.linalg.norm(a[:-1])))
    return configs


def run():
    prefix,control,prior='winner-residual','cyclic','probe-gallery'
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
    mined=[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Winner()):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        configs=train(source,target,ids,center,mu,maps['both'],fold,checks,spins,mined)
        before={}
        for arm,beta in configs.items():
            def adjust(v):
                (s,m,c,right,probe),x,y=v
                shift=(x-mu)@maps['both']
                z,idx=inputs(v,shift)
                raw=s-shift[idx,0,None]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                return raw,m,z[:,:,0]+z[:,:,1:]@beta,right,probe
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
    save(ROOT/f'{prefix}-mined.csv',mined)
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
