"""From CameraLab after cue_products."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,
                        threadpool_limits,Both,train,verify,transform,update,rerank)


from rival_angles import calibration


from cue_rivals import rivals
from spread_offset import separation,solve,interaction


from aspect_byte import Short,features,fit_extra,design
from probe_interaction import training as matrix


def tolerance(source,target,ids):
    x,w,_,_=matrix(source,target)
    def neural(x):
        return np.column_stack([x[:,1:],np.ones(len(x))])
    a=neural(x)
    y=np.concatenate([np.frombuffer(d['blob'],'u1').reshape(-1,64)[:,23].repeat(2)/42.5-3
                      for _,_,d in source+target])-x[:,0]/np.log(2)
    reg=.1*np.eye(a.shape[1])
    reg[-1,-1]=0
    h=np.linalg.solve((a.T*w)@a+reg,a.T*w)
    p=h@y
    fit=a@p
    err=np.empty_like(y)
    assert set(np.unique(ids,return_counts=True)[1])=={2,4,8}
    for group in np.unique(ids):
        i=ids==group
        err[i]=np.linalg.solve(np.eye(i.sum())-a[i]@h[:,i],y[i]-fit[i])
        if group in [ids[0],ids[504]] or i.sum()==4:
            b=a[~i]
            direct=np.linalg.solve((b.T*w[~i])@b+reg,(b.T*w[~i])@y[~i])
            assert np.allclose(y[i]-a[i]@direct,err[i],atol=1e-8)
    scale=h@np.log(np.maximum(.02,abs(np.column_stack([y,err]))))
    def predict(x):
        z=neural(x)
        return z@p,np.maximum(.04,np.exp(z@scale))
    return predict


def evaluate(short,logs,prior):
    expand=calibration()
    checks=[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Short() if short else Both(),cal_views=expand):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        primary=train(source,target,ids,center,mu,maps['both'],fold,[],products=True)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        blocks=[features(v,short) for v in source+target]
        extra={key:np.vstack([b[key].reshape(-1,b[key].shape[-1]) for b in blocks]) for key in blocks[0] if key.startswith(('rank','margin'))}
        secondary,mn,sd=verify(source,target,ids,center,mu,maps['both'],fold,checks,spins,extra,fit_extra)
        gap,origin,_=regression(list(map(separation,source)),list(map(separation,target)),.1,True)
        assert np.array_equal(mu,origin)
        tol=tolerance(source,target,ids)
        before={}
        for name in ['all96_scaled_secondary']:
            def prepare(v):
                return (*update(v,primary[name],mu,maps['both']),features(rerank(v,primary[name])[0],short))
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode in ('margin','rank'):
                for strategy,weight in [('control',0),('zero',1),('zero',2),('learn',1),('learn',2)]:
                    kind='add'
                    key=mode if kind=='base' else mode+'_shape'
                    _,mean,std=secondary[key]
                    slopes=secondary[key,kind]
                    def predict(v,entry):
                        (s,m,c,right,probe),xq,_,deltas=v
                        a=np.dstack([transform(xq,mn,sd,'spread'),(deltas[key]-mean)/std])
                        b=design(a,kind)
                        b[:,:,:34]=xq
                        x=entry[1]
                        shift=(x-origin)@gap['both']
                        idx=2*probe+np.arange(len(x))%2
                        expected,scales=tol(x)
                        diff=deltas[key][:,:,56]
                        learned=int(strategy=='learn')
                        penalty=weight*np.maximum(0,abs(diff-learned*expected[idx])/scales[idx,learned]-2)
                        return (s,m,c+b@slopes-.5*shift[idx,1]-penalty,right,probe),penalty
                    tests={k:predict(v,panels[k]) for k,v in data.items()}
                    penalties={k:v[1] for k,v in tests.items()}
                    tests={k:v[0] for k,v in tests.items()}
                    cb=[predict(v,e)[0] for v,e in zip(training,cal)]
                    arm=mode+'_'+(strategy+str(weight) if weight else 'add')
                    gs.observe(fold,arm,cb,tests,4,2000)
                    gate=gs.audit[-2]
                    for k,(s,m,c,right,probe) in tests.items():
                        ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                        hit=ok[:,:44]&right
                        err=ok[:,44:]
                        idx=2*probe+np.arange(probe.shape[1])%2
                        _,x,y=panels[k]
                        thin=x[idx,0]<np.log(.5)
                        rec=np.frombuffer(y['blob'],'u1').reshape(len(s),64)
                        i=fold,mode,k
                        if not weight:
                            before[i]=hit,err,s
                        old,bad,raw=before[i]
                        assert np.array_equal(raw,s)
                        z=penalties[k]
                        for h in [0,1]:
                            a,b=thin[:,:44]==h,thin[:,44:]==h
                            logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h,
                                clipped=y.get('clipped',0) if not h else 0,
                                known=a.sum(),absent=b.sum(),correct=(hit&a).sum(),unknown=(err&b).sum(),
                                gained=(hit&~old&a).sum(),lost=(~hit&old&a).sum(),
                                added=(err&~bad&b).sum(),prevented=(~err&bad&b).sum(),
                                penalized=((z>0)&(thin==h)).sum(),amount=z[thin==h].sum()))


if __name__=='__main__':
    gs.rows,gs.audit=[],[]
    logs,prior=[],{}
    with threadpool_limits(1):
        evaluate(True,logs,prior)
        for arm in ['rank_add','margin_add']:
            old=[r for r in table('aspect-byte') if r['arm']==arm]
            new=[r for r in gs.rows if r['arm']==arm]
            assert len(old)==len(new)==64
            assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==640 and len(gs.audit)==40
    save(ROOT/'aspect-scale.csv',gs.rows)
    save(ROOT/'aspect-scale-audit.csv',gs.audit)
    save(ROOT/'aspect-scale-paired.csv',logs)
