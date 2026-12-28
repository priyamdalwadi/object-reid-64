"""Test a shared nonlinear match function without changing enrolled records."""
from types import SimpleNamespace
from candidate import (np,BASE,ROOT,csv,save,masked,gates,gallery,trials,adjust,
                       audit,threadpool_limits,load_inputs,candidate_scores,
                       train,samples,optimize)
from quarter_final import measurements
from two_way import query_offsets


def scorer(fit,family,a,ev,log):
    coef,bias,scale=train(fit)
    assert len(coef)==12
    left,right=np.triu_indices(12)
    if family!='both':
        use={'linear':np.zeros(len(left),bool),'square':left==right,'cross':left!=right}[family]
        left,right=left[use],right[use]
    def products(z):
        u=np.tanh(z)
        return a*u[...,left]*u[...,right]
    groups=samples(fit,scale)
    for label,(x,w,q,g) in groups.items():
        if label:
            w=1/np.bincount(q)[q]
            w=w/w.sum()
        # samples already folds the label sign into the design.
        extra=x[:,[-1]]*products(x[:,:12])
        groups[label]=np.column_stack([x[:,:12],extra,x[:,-1]]),w,q,g
    extended=SimpleNamespace(mean_=np.r_[scale.mean_,np.zeros(len(left))],
                             scale_=np.r_[scale.scale_,np.ones(len(left))])
    base=np.r_[coef,np.zeros(len(left))],bias,extended
    model=optimize(groups,base,{False:.05,True:.30},log,by_id=True)
    def expand(x):
        return (x-scale.mean_)/scale.scale_
    def predict(data):
        x,valid=data
        features=np.concatenate([x,products(expand(x))],axis=-1)
        return masked(model,(features,valid))
    mat=np.zeros((12,12))
    mat[left,right]=a*model[0][12:]
    linear=model[0][:12]*scale.scale_
    u=np.tanh(expand(ev[0][ev[1]]))
    derivative=linear+(1-u*u)*(u@(mat+mat.T))
    log.update(terms=len(left),extra_bytes=model[0][12:].nbytes,
               reversed_fraction=np.mean(derivative*linear<0))
    return predict


def run():
    rows=[]
    logs=[]
    prior={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/'two-way-gates.csv').open())
           if r['limit']=='24' and r['beta']=='0.5'}
    modes=[('linear',0)]+[(name,a) for name in ['square','cross','both'] for a in [.5,1]]
    for i,original,scale,ca,ev,flags,packs,cohorts,fit_values,fit in load_inputs(True,True,with_fit=True):
        for family,a in modes:
            mode=family+str(a)
            log=dict(mode=mode,panel=i)
            model=scorer(fit,family,a,ev,log)
            logs.append(log)
            scores=[]
            for data,(pack,values) in zip([ca,ev],packs):
                assert pack[-1].shape==(140,64) and pack[-1].dtype==np.uint8
                q=query_offsets(pack,values,cohorts['all'][0],fit_values,model,scale,'',i,[])
                off,_=candidate_scores(pack,values,*cohorts['setup'],model,scale)
                raw=model(data)
                if not a:
                    assert np.allclose(raw,masked(original,data),rtol=0,atol=1e-7)
                s=adjust(raw,.25*off['maximum'])
                scores.append(np.where(data[1],s-.25*q[:,None],s))
            c,e=scores
            cal=[gallery(c,0)[:2]]
            t=np.nextafter(np.sort(measurements(cal)[2])[-25],np.inf)
            h=gates(cal,.5)[1]
            block=trials(e,140)
            for scope,n in [('first',1),('all',140)]:
                d=audit(block[:n],'sum',t,h)
                if not a:
                    assert all(d[k]==int(prior[scope,str(i)][k]) for k in d)
                d['raw_hits']=d['rank']-d['raw_reject']
                rows.append(dict(mode=mode,scope=scope,panel=i,t=t,h=h,**d))
        print('panel',i,flush=True)
    for mode in dict.fromkeys(r['mode'] for r in rows):
        for scope in ['first','all']:
            group=[r for r in rows if r['mode']==mode and r['scope']==scope]
            assert len(group)==3
            d={key:sum(r[key] for r in group) for key in list(rows[0])[5:]}
            rows.append(dict(mode=mode,scope=scope,panel='pooled',t='',h='',**d))
            print(mode,scope,d['correct'],d['unknown'],d['false_pairs'],d['raw_hits'],d['wrong'])
    save(ROOT/'interactions.csv',rows)
    save(ROOT/'interactions-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
