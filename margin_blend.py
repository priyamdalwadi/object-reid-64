"""Run from CameraLab after identity_budget."""
from aspect_byte import (split,samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits,
                        train,verify,transform,update,rerank,calibration,features,design,Short,
                        separation,solve)
from identity_budget import grouped,count

PENALTIES=(1,.5)


def fit_extra(key,aug,t,w,offset,sd,configs,checks,fold):
    if not key.endswith('_shape'):
        return
    a=design(aug,'add')
    norms={}
    for factor in PENALTIES:
        weight=w/factor
        assert np.array_equal(weight*factor,w)
        p,g,n=solve(a,t,weight,offset)
        norms[factor]=np.linalg.norm(p[:-1])
        checks.append(dict(fold=fold,arm=key+'_x'+str(factor),width=a.shape[1],norm=norms[factor],gradient=g,iterations=n))
        p[:34]/=sd
        configs[key,factor]=p[:-1]
    assert np.all(np.diff([norms[k] for k in sorted(norms)])<=1e-6)


def run():
    short=True
    logs=[]
    expand=calibration()
    checks=[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Short(),cal_views=expand):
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
        before={}
        for name in ['all96_scaled_secondary']:
            def prepare(v):
                return (*update(v,primary[name],mu,maps['both']),features(rerank(v,primary[name])[0],short))
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode in ['margin']:
                for mix in [0,.25,.5,.75,1]:
                    key=mode+'_shape'
                    _,mean,std=secondary[key]
                    left,right_param=secondary[key,1],secondary[key,.5]
                    slopes=(1-mix)*left+mix*right_param
                    def predict(v,entry):
                        (s,m,c,right,probe),xq,_,deltas=v
                        a=np.dstack([transform(xq,mn,sd,'spread'),(deltas[key]-mean)/std])
                        b=design(a,'add')
                        b[:,:,:34]=xq
                        x=entry[1]
                        shift=(x-origin)@gap['both']
                        idx=2*probe+np.arange(len(x))%2
                        confidence=c+b@slopes-.5*shift[idx,1]
                        base=c-.5*shift[idx,1]
                        assert np.allclose(confidence,(1-mix)*(base+b@left)+mix*(base+b@right_param),rtol=0,atol=1e-10)
                        return s,m,confidence,right,probe
                    tests={k:predict(v,panels[k]) for k,v in data.items()}
                    cb=[predict(v,e) for v,e in zip(training,cal)]
                    arm={0:'margin_add_id2',1:'margin_add_id2_x0.5'}.get(mix,'mix'+str(mix))
                    hits,neg,raw,t,h=grouped(cb)[2]
                    gs.observe(fold,arm,cb,tests,4,2000)
                    del gs.rows[-32:]
                    g=gs.audit[-2]
                    a=count(((j%6,v) for j,v in enumerate(cb)),t,h)
                    assert a[:3]==(hits,-neg,-raw) and a[3]<=2 and a[2]<=8236
                    values=count(((k[0],v) for k,v in tests.items()),t,h)
                    g.update(correct=hits,unknown=-neg,false_pairs=-raw,t=t,h=h,budget='',least_unknown='',
                             cal_ids=a[3],cal_max=a[4],test_ids=values[3],test_max=values[4])
                    gs.audit[-1].update(cal_ids='',cal_max='',test_ids='',test_max='')
                    for k,(s,m,c,right,probe) in tests.items():
                        ok=(s.max(2)>=t)&(c>=h)
                        hit=ok[:,:44]&right
                        err=ok[:,44:]
                        assert len(panels[k][2]['blob'])==64*len(s)
                        if mix==0:
                            before[k]=hit,err,s
                        old,bad,ref=before[k]
                        assert np.array_equal(s,ref)
                        info=dict(fold=fold,arm=arm,category=k[0],start=k[1])
                        logs.append(dict(**info,correct=hit.sum(),unknown=err.sum(),gained=(hit&~old).sum(),
                            lost=(~hit&old).sum(),added=(err&~bad).sum(),prevented=(~err&bad).sum()))
                        for scope,n in [('first',1),('all',len(s))]:
                            gs.rows.append(dict(**info,scope=scope,correct=hit[:n].sum(),known=hit[:n].size,
                                unknown=err[:n].sum(),absent=err[:n].size,wrong=(ok[:n,:44]&~right[:n]).sum(),
                                false_pairs=(s[:n][m[:n]]>=t).sum(),pairs=m[:n].sum()))
                    rows=[r for r in gs.rows[-32:] if r['scope']=='all']
                    assert tuple(sum(r[k] for r in rows) for k in ['correct','unknown','false_pairs'])==values[:3]
    for arm in ['margin_add_id2_x0.5','margin_add_id2']:
        old=[r for r in table('verifier-ridge') if r['arm']==arm]
        new=[r for r in gs.rows if r['arm']==arm]
        assert len(old)==len(new)==64
        assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==320 and len(gs.audit)==20
    save(ROOT/'margin-blend.csv',gs.rows)
    save(ROOT/'margin-blend-audit.csv',gs.audit)
    save(ROOT/'margin-blend-fit.csv',checks)
    save(ROOT/'margin-blend-paired.csv',logs)


if __name__=='__main__':
    gs.rows,gs.audit=[],[]
    with threadpool_limits(1):
        run()
