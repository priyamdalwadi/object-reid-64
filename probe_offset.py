"""From CameraLab after probe_offset_extract."""
import gate_sweep as gs
from query_margin import (prepare,combine,normalize,np,ROOT,table,save,threadpool_limits,
                          head,FIELDS,project,batch,residuals)
from dual_gate import split,subset


def labels(z,u,rival=.5):
    i=np.arange(len(z))
    mate=i//2
    masked=z.copy()
    masked[i,mate]=-np.inf
    a,b=np.argsort(-masked,kind='stable')[:,:2].T
    assert ((a!=mate)&(b!=mate)).all()
    pos=u[i,mate]+.5*(z[i,mate]-z[i,a])
    neg=u[i,a]+.5*(z[i,a]-z[i,b])
    return (1-rival)*np.column_stack([z[i,mate],pos])+rival*np.column_stack([z[i,a],neg])


def regression(source,target,ridge=1,combined_only=False):
    def stack(panels):
        return np.vstack([v[1] for v in panels]),np.vstack([v[2] for v in panels])
    x0,y0=stack(source)
    x1,y1=stack(target)
    assert len(x0)==504 and len(x1) in tuple(8*n for n in (131,132,134,154,156,159,161,192,195))
    w=np.r_[np.full(len(x0),126/len(x0)),np.full(len(x1),126/len(x1))]
    x,y=np.vstack([x0,x1]),np.vstack([y0,y1])
    mu,center=np.average(x,axis=0,weights=w),np.average(y,axis=0,weights=w)
    sd=np.sqrt(np.average((x[:,0]-mu[0])**2,weights=w))
    scale=np.ones(len(mu))
    scale[0]=sd
    x=(x-mu)/scale
    out={'full':np.zeros((len(mu),2))}
    choices=[('aspect',slice(1)),('neural',slice(1,None)),('both',slice(None))]
    for arm,sl in choices[-1:] if combined_only else choices:
        a=x[:,sl]
        coef=np.linalg.solve((a.T*w)@a+ridge*np.eye(a.shape[1]),(a.T*w)@(y-center))
        padded=np.zeros_like(out['full'])
        padded[sl]=coef
        assert np.allclose(a@coef,x@padded)
        out[arm]=padded/scale[:,None]
    return out,mu,center


def samples(ratios,enrich=None,extra_inputs=None,records=False,hook=None,target_hook=None,adapter=None,
            pair_hook=None,cal_views=None,expose=False,omit=None,projection=None):
    wh=np.load(ROOT/'probe-wh.npy')
    if extra_inputs is not None:
        wh=np.column_stack([wh,extra_inputs])
    codes=np.load(ROOT/'side-delta.npy')
    original=[]
    def attach(d,i):
        assert np.array_equal(d['lab'],codes[i,:16])
        result=dict(d,lab=np.column_stack([d['lab'],wh[i]]))
        if adapter is not None:
            result=adapter.inputs(result,i)
        if len(i)==2928:
            original.append(result)
        return result
    refs=[]
    categories=[]
    def tag(ref,cat):
        categories.append(cat)
        return ref
    model,transforms,train,cal,halves=prepare(attach,refs,tag if adapter is None else adapter.reference,omit=omit)
    if hasattr(target_hook,'initialize'):
        target_hook.initialize(train,refs)
    order,fam,_=split()
    roles=[set(v.ravel()) for v in np.split(fam,[40,80],axis=1)]
    assert sum(map(len,roles))==len(set.union(*roles)) and len(roles[-1])==251
    extra=[subset(original[0],(ix[80:,None]*4+np.arange(4)).ravel()) for ix in order]
    for fold in range(2):
        fit_views={k:d for k,d in halves[1-fold].items() if k[0]!=omit}
        if projection is not None:
            assert adapter is None and len(categories)==len(refs)
            projection(fold,omit,transforms,model,train,dict(zip(categories,refs)),fit_views)
        bank={}
        for k,_,width in FIELDS:
            model[k+'_proj']=transforms[fold,'blend',k]
            raw=np.vstack([d[k] for (_,angle),d in fit_views.items() if angle==0])
            bank[k]=normalize(project(model,k,raw)[:,:width]).astype(float)
        res=residuals(bank)
        if hasattr(pair_hook,'bind'):
            pair_hook.bind(fold,model,bank,fit_views)
        def make(d,export=None,directions=None):
            clean=dict(d,lab=d['lab'][:,:16].astype('u1'))
            if hasattr(adapter,'comparison'):
                clean=adapter.comparison(clean,d)
            pair=batch(model,bank,res,clean,[],export,directions)['centroid']
            if hasattr(pair_hook,'repack'):
                pair_hook.repack(d,pair,export,directions)
            return pair
        if pair_hook is None:
            x,y=make(train)
        else:
            export,directions=[],[]
            x,y=make(train,export,directions)
            pair_hook.fit(train,x,y,export,directions)
        primary,secondary=head(x),head(y)
        if hook is not None:
            hook.setup(train)
        def sample(d,blind=False):
            export=[] if records else None
            directions=[] if records else None
            a,b=make(d,export,directions)
            z,u=primary(a),secondary(b)
            size=d['lab'][1::2,16:]
            vectors=np.hstack([normalize((d[k][1::2]-model[k+'_mean']).astype(float))
                               for k,_,_ in FIELDS])/np.sqrt(2)
            x=np.column_stack([np.log(size[:,0]/size[:,1]),vectors])
            entry=combine(z,u)[0]['scaled_score'],x,({} if blind else {r:labels(z,u,r) for r in ratios})
            if records:
                entry[2].update(query=np.hstack([v for _,v in directions[-2:]]),blob=export[0][0],raw=z,secondary=u)
            if pair_hook is not None:
                pair_hook.add(entry,d,a,b,export,directions)
            if extra_inputs is not None:
                entry=entry[0],np.column_stack([x,size[:,2:]]),entry[2]
            if hook is not None:
                hook.add(entry,d,make,secondary)
            return enrich(entry,z,u) if enrich and not blind else entry
        source=list(map(sample,extra))
        target=list(map(sample,fit_views.values()))
        if target_hook is not None:
            target_hook(fold,fit_views,target,model,bank,make,primary,secondary)
        result=fold,source,target,list(map(sample,cal if cal_views is None else cal_views(cal))),{k:sample(d) for k,d in halves[fold].items()}
        yield (*result,sample) if expose else result


def run(tail=False,genuine=False):
    tail=tail or genuine
    changes=[]
    ratios=[.5,.75,1.] if tail else [.5]
    if genuine:
        ratios=[.5,.25,0.]
    gs.rows,gs.audit=[],[]
    logs=[]
    for fold,source,target,calibration,panels in samples(ratios):
        configs={}
        for rival in ratios:
            def select(panels):
                return [(block,x,y[rival]) for block,x,y in panels]
            for penalty in [1.,.1] if tail else [1.]:
                maps,mu,center=regression(select(source),select(target),penalty,tail)
                for key in ['both'] if tail else maps:
                    name=f'r{round(100*rival)}p{round(10*penalty)}' if tail else key
                    configs[name]=maps[key],mu,center,rival
        controls={}
        for arm,(w,mu,center,rival) in configs.items():
            def adjust(v,cat,angle,role):
                (s,m,c,right,probe),x,y=v
                y=y[rival]
                shift=(x-mu)@w
                idx=2*probe+np.arange(len(x))%2
                raw=s-shift[idx,0,None]
                conf=c-shift[idx,1]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                assert np.allclose(raw-raw[:,:,:1],s-s[:,:,:1])
                for i,label in enumerate(['raw','confidence']):
                    logs.append(dict(fold=fold,arm=arm,role=role,category=cat,start=angle,
                        panel=len(s),field=label,n=len(x),lo=shift[:,i].min(),hi=shift[:,i].max(),
                        sse=((y[:,i]-center[i]-shift[:,i])**2).sum()))
                return raw,m,conf,right,probe
            tests={k:adjust(v,*k,'development') for k,v in panels.items()}
            gs.observe(fold,arm,[adjust(v,str(i),0,'cal') for i,v in enumerate(calibration)],tests)
            if genuine:
                gate=gs.audit[-2]
                for key,(s,m,c,right,_) in tests.items():
                    ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                    hit=ok[:,:44]&right
                    err=ok[:,44:]
                    idx=(arm.split('p')[-1],key)
                    if rival==.5:
                        controls[idx]=hit,err
                    else:
                        oldhit,olderr=controls[idx]
                        changes.append(dict(fold=fold,arm=arm,category=key[0],start=key[1],
                            gained=(hit&~oldhit).sum(),lost=(~hit&oldhit).sum(),
                            added=(err&~olderr).sum(),prevented=(~err&olderr).sum()))
    old=[r for r in table('probe-offset' if tail else 'gate-sweep')
         if r['arm']==('both' if tail else 'centroid')]
    new=[r for r in gs.rows if r['arm']==('r50p10' if tail else 'full')]
    assert len(old)==len(new)==64
    for a,b in zip(old,new):
        assert all(str(v)==a[k] for k,v in b.items() if k!='arm')
    assert len(gs.rows)==(384 if tail else 256) and len(gs.audit)==(24 if tail else 16)
    for audit in gs.audit:
        if audit['role']!='hindsight':
            continue
        rows=[r for r in gs.rows if r['scope']=='all' and r['fold']==audit['fold']
              and r['arm']==audit['arm']]
        def total(field):
            return sum(r[field] for r in rows)
        assert all(total(k)==audit[k] for k in ['known','absent','pairs'])
        if total('unknown')<=audit['budget'] and total('false_pairs')<=audit['cap']:
            assert total('correct')<=audit['correct']
    prefix='probe-tail' if tail else 'probe-offset'
    if genuine:
        prefix='probe-genuine'
        for key in ['r50p1','r50p10']:
            old=[r for r in table('probe-tail') if r['arm']==key]
            new=[r for r in gs.rows if r['arm']==key]
            assert len(old)==len(new)==64
            assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
        assert len(changes)==128
        save(ROOT/'probe-genuine-changes.csv',changes)
    save(ROOT/(prefix+'.csv'),gs.rows)
    save(ROOT/(prefix+'-audit.csv'),gs.audit)
    save(ROOT/(prefix+'-fit.csv'),logs)


if __name__=='__main__':
    import sys
    with threadpool_limits(1):
        run('--tail' in sys.argv,'--genuine' in sys.argv)
