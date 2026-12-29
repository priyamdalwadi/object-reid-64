"""From CameraLab after cue_products."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,
                        threadpool_limits,Both,train,verify,transform,update,rerank)


def rivals(v):
    (s,_,_,_,probe),x,y=v
    idx=2*probe+np.arange(len(x))%2
    order=np.argsort(-s,axis=2,kind='stable')
    ids=(order+np.arange(len(s))[:,None,None])%len(s)
    assert np.array_equal(ids[:,:,0],y['win'])
    assert (ids[:,:,1:]!=ids[:,:,:1]).all() and ids.shape[2]==22
    assert np.array_equal(y['fields'][idx,y['win'],:30],y['pair'])
    total=np.zeros_like(y['pair'],dtype=float)
    result={}
    for k in range(1,22):
        total+=y['fields'][idx,ids[:,:,k],:30]
        if k in (1,3,21):
            result['top'+str(k)]=y['pair']-total/k
    return result


def run():
    prefix='rival-fields'
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Both()):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        primary=train(source,target,ids,center,mu,maps['both'],fold,[],products=True)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        blocks=list(map(rivals,source+target))
        extra={key:np.vstack([b[key].reshape(-1,30) for b in blocks]) for key in blocks[0]}
        secondary,mn,sd=verify(source,target,ids,center,mu,maps['both'],fold,checks,spins,extra)
        before={}
        for name in ['all96_scaled_secondary']:
            def prepare(v):
                return (*update(v,primary[name],mu,maps['both']),rivals(rerank(v,primary[name])[0]))
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode in ['spread',*extra]:
                arm='all96_scaled_spread_1' if mode=='spread' else mode
                def adjust(v):
                    (s,m,c,right,probe),xq,_,deltas=v
                    a=transform(xq,mn,sd,'spread')
                    a[:,:,:34]=xq
                    if mode=='spread':
                        slopes=secondary[mode]
                    else:
                        slopes,mean,std=secondary[mode]
                        a=np.dstack([a,(deltas[mode]-mean)/std])
                    return s,m,c+a@slopes,right,probe
                tests={k:adjust(v) for k,v in data.items()}
                gs.observe(fold,arm,list(map(adjust,training)),tests)
                gate=gs.audit[-2]
                for k,(s,m,c,right,probe) in tests.items():
                    ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                    hit=ok[:,:44]&right
                    err=ok[:,44:]
                    key=k
                    if mode=='spread':
                        before[key]=hit,err,s,right
                    oldhit,olderr,raw,rank=before[key]
                    assert len(panels[k][2]['blob'])==64*len(s)
                    assert np.array_equal(raw,s) and np.array_equal(rank,right)
                    changed=data[k][2]
                    for h in [0,1]:
                        a,b=changed[:,:44]==h,changed[:,44:]==h
                        logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],switched=h,score_sd=s.std(),
                            known=a.sum(),absent=b.sum(),rank=(right&a).sum(),
                            correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                            unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
    save(ROOT/f'{prefix}-fit.csv',checks)
    for control in ['all96_scaled_spread_1']:
        old=[r for r in table('cue-products') if r['arm']==control]
        new=[r for r in gs.rows if r['arm']==control]
        assert len(old)==len(new)==64
        assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==256 and len(gs.audit)==16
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
