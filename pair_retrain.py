"""From CameraLab after pair_stack."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits,
                        Both,train,verify,transform,update,rerank)


def fit_group(group,config,replace):
    out=[]
    for v in group:
        entry,changed=rerank(v,config)
        _,_,y=entry
        assert y['blob']==v[2]['blob']
        if replace:
            entry=enrich(entry,y['raw'],y['secondary'])
        else:
            assert np.array_equal(y['cyclic'],v[2]['cyclic'])
        out.append(entry)
    return out


def corrected(v,model):
    (s,m,c,right,probe),xq,_=v
    if model is None:
        return v[0]
    secondary,mn,sd=model
    a=transform(xq,mn,sd,'spread')
    a[:,:,:34]=xq
    return s,m,c+a@secondary['spread'],right,probe


def add_prior(row,changed,hit,err,past,failed):
    i,j=changed[:,:44]==row['switched'],changed[:,44:]==row['switched']
    row.update(prior_gained=(i&hit&~past).sum(),prior_lost=(i&~hit&past).sum(),
               prior_added=(j&err&~failed).sum(),prior_prevented=(j&~err&failed).sum())


def run():
    prefix='pair-retrain'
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
        primary=train(source,target,ids,center,mu,maps['both'],fold,checks)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        original_head=verify(source,target,ids,center,mu,maps['both'],fold,[],spins)
        for name in ['all96_secondary','mine96_secondary']:
            base=name.split('_')[0]
            config=primary[name]
            before={}
            for replace in [False,True]:
                a,b=[fit_group(group,config,replace) for group in [source,target]]
                fitted,m,ct=regression(select(a),select(b),.1,True)
                assert np.array_equal(m,mu)
                if not replace:
                    assert np.array_equal(fitted['both'],maps['both']) and np.array_equal(ct,center)
                model=verify(a,b,ids,ct,m,fitted['both'],fold,[],spins)
                def prepare(v):
                    result=update(v,config,m,fitted['both'])
                    s=result[0][0]
                    assert np.array_equal(s.argmax(2),rerank(v,config)[0][0][0].argmax(2))
                    return result
                test={k:prepare(v) for k,v in panels.items()}
                calibration=list(map(prepare,cal))
                arms={base+'_offset':None,base+'_both':model} if replace else {
                      name:None,base+'_spread_1':original_head,base+'_verifier':model}
                for arm,head in arms.items():
                    tests={k:corrected(v,head) for k,v in test.items()}
                    gs.observe(fold,arm,[corrected(v,head) for v in calibration],tests)
                    gate=gs.audit[-2]
                    for k,(s,mask,c,right,probe) in tests.items():
                        ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                        hit=ok[:,:44]&right
                        err=ok[:,44:]
                        changed=test[k][2]
                        assert len(panels[k][2]['blob'])==64*len(s)
                        if arm==name:
                            before[k]=hit,err,s,right,changed
                        oldhit,olderr,raw,rank,switch=before[k]
                        if arm==base+'_spread_1':
                            before[k,'prior']=hit,err
                        assert np.array_equal(s.argmax(2),raw.argmax(2))
                        assert np.allclose(s-s[:,:,:1],raw-raw[:,:,:1])
                        assert np.array_equal(rank,right) and np.array_equal(changed,switch)
                        if not replace:
                            assert np.array_equal(s,raw)
                        for h in [0,1]:
                            i,j=changed[:,:44]==h,changed[:,44:]==h
                            row=dict(fold=fold,arm=arm,category=k[0],start=k[1],switched=h,
                                known=i.sum(),absent=j.sum(),correct=(i&hit).sum(),unknown=(j&err).sum(),
                                gained=(i&hit&~oldhit).sum(),lost=(i&~hit&oldhit).sum(),
                                added=(j&err&~olderr).sum(),prevented=(j&~err&olderr).sum())
                            if arm!=name:
                                add_prior(row,changed,hit,err,*before[k,'prior'])
                            logs.append(row)
                if not replace:
                    for row in logs:
                        if row['fold']==fold and row['arm']==name:
                            k=row['category'],row['start']
                            past,failed=before[k,'prior']
                            hit,err,_,_,changed=before[k]
                            add_prior(row,changed,hit,err,past,failed)
    for control in ['all96_secondary','mine96_secondary','all96_spread_1','mine96_spread_1']:
        old=[r for r in table('pair-stack') if r['arm']==control]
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
