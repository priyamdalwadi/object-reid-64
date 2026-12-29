"""From CameraLab after cue_products."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,
                        threadpool_limits,Both,train,verify,transform,update,rerank)


from rival_angles import calibration


from cue_rivals import rivals
from winner_residual import solve

from lead_quality import interaction,fit_extra


def curves(v,mode,secondary,mn,sd):
    (s,m,c,right,probe),x,_,d=v
    _,mean,std=secondary[mode]
    p=secondary[mode,'gap']
    def direct(q):
        a=np.dstack([transform(q,mn,sd,'spread'),(d[mode]-mean)/std])
        b=interaction(a,'gap')
        b[:,:,:34]=q
        return c+b@p+.5*(q[:,:,1]-x[:,:,1])
    original=direct(x)
    gap=x[:,:,1].ravel()
    assert gap.min()>0
    z=(x-mn)/sd
    u=np.dstack([z,(d[mode]-mean)/std])
    u[:,:,1]=0
    a=(.5+p[1]+p[35]*np.tanh(z[:,:,33])/sd[1]).ravel()
    b=(u@p[123:]).ravel()
    def variable(g,A,B):
        t=(g-mn[1])/sd[1]
        return g*A+np.tanh(t)*(B+p[124]*t)
    fixed=original.ravel()-variable(gap,a,b)
    for value in [0,7.25,256]:
        q=x.copy()
        q[:,:,1]=value
        assert np.allclose(direct(q).ravel(),fixed+variable(value,a,b),atol=1e-9,rtol=0)
    knots=np.arange(1025)*.25
    out={k:np.empty_like(gap) for k in ['grid','lower','upper']}
    endpoint=violations=0
    for i in range(0,len(gap),512):
        j=slice(i,i+512)
        g=np.clip(gap[j]*4,0,1024)
        lo=np.minimum(g.astype(int),1023)
        r=np.arange(len(g))
        grid=fixed[j,None]+variable(knots,a[j,None],b[j,None])
        low=np.minimum.accumulate(grid[:,::-1],axis=1)[:,::-1]
        high=np.maximum.accumulate(grid,axis=1)
        assert (low<=grid).all() and (grid<=high).all()
        assert (np.diff(low)>=0).all() and (np.diff(high)>=0).all()
        violations+=(np.diff(grid)<0).any(1).sum()
        endpoint+=((low[r,lo]==grid[:,-1])&(grid[r,lo]>low[r,lo])).sum()
        for k,y in [('grid',grid),('lower',low),('upper',high)]:
            out[k][j]=y[r,lo]+(g-lo)*(y[r,lo+1]-y[r,lo])
    out['mid']=(out['lower']+out['upper'])/2
    out['original']=original.ravel()
    stats=dict(total=len(gap),clamped=(gap>256).sum(),endpoint=endpoint,nonmonotone=violations,
               max_gap=gap.max(),max_error=abs(out['grid']-out['original']).max(),
               lower_changes=(out['lower']<out['grid']).sum(),upper_changes=(out['upper']>out['grid']).sum())
    return {k:(s,m,y.reshape(c.shape),right,probe) for k,y in out.items()},stats


def run():
    prefix='gap-envelope'
    diag=[]
    expand=calibration()
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Both(),cal_views=expand):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        primary=train(source,target,ids,center,mu,maps['both'],fold,[],products=True)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        blocks=list(map(rivals,source+target))
        extra={key:np.vstack([b[key].reshape(-1,b[key].shape[-1]) for b in blocks]) for key in ('margin','rank')}
        secondary,mn,sd=verify(source,target,ids,center,mu,maps['both'],fold,checks,spins,extra,fit_extra)
        before={}
        for name in ['all96_scaled_secondary']:
            def prepare(v):
                return (*update(v,primary[name],mu,maps['both']),rivals(rerank(v,primary[name])[0]))
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode in extra:
                def tab(v,key):
                    out,stats=curves(v,mode,secondary,mn,sd)
                    diag.append(dict(fold=fold,mode=mode,group=key[0],start=key[1],**stats))
                    return out
                results={k:tab(v,k) for k,v in data.items()}
                calblocks=[tab(v,('cal',j)) for j,v in enumerate(training)]
                for kind in ['original','grid','lower','upper','mid']:
                    tests={k:v[kind] for k,v in results.items()}
                    blocks=[v[kind] for v in calblocks]
                    count,div=4,2000
                    arm=mode+'_gap_2000'+('' if kind=='original' else '_'+kind)
                    gs.observe(fold,arm,blocks[:6*count],tests,count,div)
                    gate=gs.audit[-2]
                    failed=set()
                    for j,(s,_,c,_,probe) in enumerate(blocks[:6*count]):
                        bad=((s.max(2)>=gate['t'])&(c>=gate['h']))[:,44:]
                        failed.update((j%6,int(i)) for i in probe[:,44:][bad])
                    seen=set()
                    for k,(s,m,c,right,probe) in tests.items():
                        ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                        hit=ok[:,:44]&right
                        err=ok[:,44:]
                        key=k,count
                        if kind=='original':
                            before[key]=hit,err,s,right
                        oldhit,olderr,raw,rank=before[key]
                        if kind=='grid':
                            before[key]=hit,err,s,right
                        assert len(panels[k][2]['blob'])==64*len(s)
                        assert np.array_equal(raw,s) and np.array_equal(rank,right)
                        seen.update((k[0],int(i)) for i in probe[:,44:][err])
                        changed=data[k][2]
                        for h in [0,1]:
                            a,b=changed[:,:44]==h,changed[:,44:]==h
                            logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],switched=h,
                                known=a.sum(),absent=b.sum(),rank=(right&a).sum(),
                                correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                                unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
                    gate.update(cal_products=len(failed),test_products=len(seen))
                    gs.audit[-1].update(cal_products='',test_products='')
    save(ROOT/f'{prefix}-grid.csv',diag)
    for control in ['margin_gap_2000','rank_gap_2000']:
        old=[r for r in table('lead-quality') if r['arm']==control]
        new=[r for r in gs.rows if r['arm']==control]
        assert len(old)==len(new)==64
        assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==640 and len(gs.audit)==40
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
