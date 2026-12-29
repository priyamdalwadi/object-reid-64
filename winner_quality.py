"""Run from CameraLab after winner_residual."""
from winner_residual import (split,deletion,samples,enrich,regression,gs,np,ROOT,table,save,
                             threadpool_limits,Winner,solve,inputs)
from segment import decode


def step(v):
    y=v[2]
    buf=np.frombuffer(y['blob'],'u1').reshape(-1,64)
    valid=buf[:,48::4]>0
    diff=abs(decode(buf[:,24:32])).reshape(-1,4,4)
    assert not diff[~valid].any()
    size=diff.sum((1,2))/(4*np.maximum(1,valid.sum(1)))
    return size[y['win']]


def design(x,mu,sd,name):
    z=(x-mu)/sd
    columns=[z[...,:33]]
    if name!='all33':
        columns.append(z[...,33:])
    if name in ('aspect','both'):
        columns.append(z[...,:33]*np.tanh(z[...,2:3]))
    if name in ('spread','both'):
        columns.append(z[...,:33]*np.tanh(z[...,33:]))
    return np.concatenate(columns,axis=-1)


def train(source,target,ids,center,mu,coef,fold,checks,spins,extras=None,extend=None):
    out,full=deletion(source,target,ids,center)
    a,b,weights,roles=[],[],[],[]
    pairs,steps=[],[]
    start=0
    for j,v in enumerate(source+target):
        size=len(v[1])
        sl=slice(start,start+size)
        assert np.allclose(full[sl],(v[1]-mu)@coef,atol=1e-8,rtol=0)
        z,idx=inputs(v,out[sl])
        steps.append(step(v).ravel())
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
    offset=x[:,0]
    x=np.column_stack([x[:,1:],np.log1p(np.concatenate(steps))])
    m=np.average(x,axis=0,weights=w)
    sd=np.sqrt(np.average((x-m)**2,axis=0,weights=w))
    sd[sd<1e-12]=1
    configs={}
    for name in (['spread'] if extras else ['all33','main','aspect','spread','both']):
        a=design(x,m,sd,name)
        if extras:
            for key,data in extras.items():
                assert data.shape[0]==len(x) and data.shape[1] in (30,56,64,72)
                avg=np.average(data,axis=0,weights=w)
                scale=np.sqrt(np.average((data-avg)**2,axis=0,weights=w))
                scale[scale<1e-12]=1
                aug=np.column_stack([a,(data-avg)/scale])
                p,g,n=solve(aug,t,w,offset)
                checks.append(dict(fold=fold,arm=key,gradient=g,iterations=n,
                                   norm=np.linalg.norm(p[:-1]),width=aug.shape[1]))
                p[:34]/=sd
                configs[key]=p[:-1],avg,scale
                if extend is not None:
                    extend(key,aug,t,w,offset,sd,configs,checks,fold)
        coef,grad,nit=solve(a,t,w,offset)
        width=min(34,a.shape[1])
        slopes=coef[:-1].copy()
        slopes[:width]/=sd[:width]
        configs[name]=slopes
        checks.append(dict(fold=fold,arm=name,gradient=grad,iterations=nit,
                           norm=np.linalg.norm(coef[:-1]),width=a.shape[1]))
    return configs,m,sd


def run():
    prefix,control,prior='winner-quality','all33','winner-residual'
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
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
        configs,mn,sd=train(source,target,ids,center,mu,maps['both'],fold,checks,spins)
        before={}
        for arm,beta in configs.items():
            def adjust(v):
                (s,m,c,right,probe),x,y=v
                shift=(x-mu)@maps['both']
                z,idx=inputs(v,shift)
                raw=s-shift[idx,0,None]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                xq=np.dstack([z[:,:,1:],np.log1p(step(v))])
                vq=design(xq,mn,sd,arm)
                width=min(34,vq.shape[2])
                vq[:,:,:width]=xq[:,:,:width]
                return raw,m,z[:,:,0]+vq@beta,right,probe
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
                groups=2*thin+(step(panels[k])>=2)
                for h in range(4):
                    a,b=groups[:,:44]==h,groups[:,44:]==h
                    logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h//2,high=h%2,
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
