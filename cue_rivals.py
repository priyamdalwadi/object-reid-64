"""From CameraLab after cue_products."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,
                        threadpool_limits,Both,train,verify,transform,update,rerank)


from rival_angles import calibration


def rivals(v):
    (s,_,_,_,probe),x,y=v
    idx=2*probe+np.arange(len(x))%2
    order=np.argsort(-s,axis=2,kind='stable')
    ids=(order+np.arange(len(s))[:,None,None])%len(s)
    assert np.array_equal(ids[:,:,0],y['win'])
    assert (ids[:,:,1:]!=ids[:,:,:1]).all() and ids.shape[2]==22
    a=y['fields']
    assert np.isfinite(a).all() and (a[:,:,14]>0).all()
    assert np.array_equal(a[:,:,:2],a[:,:,15:17])
    assert np.array_equal(a[idx,y['win'],:30],y['pair'])
    cols=np.r_[0:14,17:29]
    sign=np.r_[1,1,-np.ones(24)]
    best=np.full((*idx.shape,26),np.inf)
    leader=np.zeros_like(best,int)
    rank=np.zeros_like(best)
    for k in range(1,22):
        gap=y['pair']-a[idx,ids[:,:,k],:30]
        if k==1:
            base=gap
        diff=gap[...,cols]*sign
        leader[diff<best]=k
        best=np.minimum(best,diff)
        rank+=(diff>0)+.5*(diff==0)
    assert leader.min()>0 and rank.min()>=0 and rank.max()<=21
    distinct=1+np.count_nonzero(np.diff(np.sort(leader,axis=2),axis=2),axis=2)
    return dict(top1=base,margin=np.dstack([base,best]),rank=np.dstack([base,rank/21]),distinct=distinct)


def run(observer=None):
    prefix='cue-rivals'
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
        extra={key:np.vstack([b[key].reshape(-1,b[key].shape[-1]) for b in blocks]) for key in ('top1','margin','rank')}
        secondary,mn,sd=verify(source,target,ids,center,mu,maps['both'],fold,checks,spins,extra)
        before={}
        for name in ['all96_scaled_secondary']:
            def prepare(v):
                return (*update(v,primary[name],mu,maps['both']),rivals(rerank(v,primary[name])[0]))
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode in ['top1','margin','rank']:
                base='all96_scaled_spread_1' if mode=='spread' else mode
                def adjust(v):
                    (s,m,c,right,probe),xq,_,deltas=v
                    a=transform(xq,mn,sd,'spread')
                    a[:,:,:34]=xq
                    if mode=='spread':
                        slopes=secondary[mode]
                    else:
                        slopes,mean,std=secondary[mode]
                        a=np.dstack([a,(deltas[mode]-mean)/std])
                        if mode!='top1':
                            ref,avg,scale=secondary['top1']
                            assert np.allclose(a@np.pad(ref,(0,26)),a[:,:,:len(ref)]@ref)
                            assert np.allclose(mean[:30],avg) and np.allclose(std[:30],scale)
                    return s,m,c+a@slopes,right,probe
                tests={k:adjust(v) for k,v in data.items()}
                blocks=list(map(adjust,training))
                assert len(blocks)==24 and all(len(b[0])==40 for b in blocks)
                if observer is not None:
                    observer(fold,mode,blocks,tests,data,panels)
                    continue
                for count,div in [(1,500),(4,2000)]:
                    arm=base if count==1 else base+'_'+str(div)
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
                        if mode=='top1':
                            before[key]=hit,err,s,right
                        oldhit,olderr,raw,rank=before[key]
                        assert len(panels[k][2]['blob'])==64*len(s)
                        assert np.array_equal(raw,s) and np.array_equal(rank,right)
                        seen.update((k[0],int(i)) for i in probe[:,44:][err])
                        changed=data[k][2]
                        for h in [0,1]:
                            a,b=changed[:,:44]==h,changed[:,44:]==h
                            logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],switched=h,rivals=data[k][3]['distinct'][changed==h].sum(),
                                known=a.sum(),absent=b.sum(),rank=(right&a).sum(),
                                correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                                unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
                    gate.update(cal_products=len(failed),test_products=len(seen))
                    gs.audit[-1].update(cal_products='',test_products='')
    if observer is not None:
        return
    save(ROOT/f'{prefix}-fit.csv',checks)
    for control in ['top1','top1_2000']:
        old=[r for r in table('rival-angles') if r['arm']==control]
        new=[r for r in gs.rows if r['arm']==control]
        assert len(old)==len(new)==64
        assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==384 and len(gs.audit)==24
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
