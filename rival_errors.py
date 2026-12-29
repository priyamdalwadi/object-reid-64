"""From CameraLab after cue_products."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,
                        threadpool_limits,Both,train,verify,transform,update,rerank)


from rival_fields import rivals
def run():
    totals=[]
    rows=[]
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
            for mode in ['top1']:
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
                    return s,m,c+a@slopes,right,probe
                tests={k:adjust(v) for k,v in data.items()}
                arm='top1_2000'
                g,=[r for r in table('rival-angles-audit') if r['role']=='cal' and
                    r['arm']==arm and int(r['fold'])==fold]
                t,h=float(g['t']),float(g['h'])
                for k,(s,m,c,right,probe) in tests.items():
                    n=len(s)
                    win=(np.arange(n)[:,None]+s.argmax(2))%n
                    idx=2*probe+np.arange(2*n)%2
                    x=data[k][1]
                    delta=data[k][-1]['top1']
                    assert np.array_equal(x[:,:,3:33],panels[k][2]['fields'][idx,win,:30])
                    top=s.max(2)
                    assert np.array_equal(top,x[:,:,0]) and np.all(x[:,:,1]>0)
                    ok=(top>=t)&(c>=h)
                    for scope,l in [('first',1),('all',n)]:
                        old,=[r for r in table('rival-angles') if r['arm']==arm and r['scope']==scope
                               and int(r['fold'])==fold and r['category']==k[0] and int(r['start'])==k[1]]
                        for col,val in dict(correct=(right[:l]&ok[:l,:44]).sum(),
                                wrong=(~right[:l]&ok[:l,:44]).sum(),unknown=ok[:l,44:].sum(),
                                false_pairs=(s[:l][m[:l]]>=t).sum()).items():
                            assert int(old[col])==val
                    true=np.empty(2*n)
                    true[idx[:,:44]]=s[:,:44][~m[:,:44]].reshape(n,44)
                    assert np.allclose(true[idx[:,:44]],s[:,:44][~m[:,:44]].reshape(n,44))
                    known=np.zeros_like(ok)
                    known[:,:44]=right
                    masks=dict(hit=known&ok,raw_only=known&(top<t)&(c>=h),
                        confidence_only=known&(top>=t)&(c<h),both=known&(top<t)&(c<h),
                        unfamiliar=ok&(np.arange(2*n)>=44))
                    for role,b in masks.items():
                        if not b.any():
                            continue
                        columns=dict(fold=fold,category=k[0],start=k[1],role=role)
                        feat=np.column_stack([top[b]-t,c[b]-h,x[b,1],x[b,3:33],delta[b]])
                        code=probe[b]*n+win[b]
                        images=idx[b]
                        elig=0
                        if role=='unfamiliar':
                            for q,j in set(zip(images,win[b])):
                                elig+=(((q//2-np.arange(n))%n>=22)&((j-np.arange(n))%n<22)).sum()
                            assert elig>=b.sum()
                        totals.append(dict(**columns,events=b.sum(),images=len(set(images)),
                            pairs=len(set(code)),opportunities=elig,beats=(top[b]>true[images]+1e-8).sum()))
                        equal=np.vstack([feat[code==j].mean(0) for j in np.unique(code)])
                        for stat,v in [('mean',feat.mean(0)),('pair_mean',equal.mean(0)),
                                       ('p10',np.quantile(feat,.1,axis=0)),('median',np.median(feat,axis=0)),
                                       ('p90',np.quantile(feat,.9,axis=0))]:
                            rows.append(dict(**columns,stat=stat,raw=v[0],confidence=v[1],gap=v[2],
                                **{f'w{i}':z for i,z in enumerate(v[3:33])},
                                **{f'd{i}':z for i,z in enumerate(v[33:])}))
                    logs.extend((fold,k[0],int(i),int(j)) for i,j in zip(probe[masks['unfamiliar']],win[masks['unfamiliar']]))
    assert len(logs)==1047 and len(set(r[:3] for r in logs))==38
    for cat in sorted(set(r[1] for r in logs)):
        pairs=[r for r in logs if r[1]==cat]
        print(cat,len(pairs),len(set(pairs)),len(set(r[:3] for r in pairs)))
    save(ROOT/'rival-errors.csv',totals)
    save(ROOT/'rival-errors-cues.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()

