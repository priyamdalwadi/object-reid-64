"""From CameraLab after rug_domain_extract and upright_extract."""
from rug_domain_extract import panel,CATS,SIZES,table,threadpool_limits,np
from rug_planar import pairs,evaluate,ROOT,save,gate,report,StandardScaler,LogisticRegression
from look_data import audit_source


def train(groups):
    total=sum(len(d['low']) for d in groups)
    model={}
    for k in ['low','sig']:
        model[k+'_mean']=np.mean([d[k].mean(0) for d in groups],axis=0)
        model[k+'_proj']=np.random.default_rng(2026).normal(size=(groups[0][k].shape[1],128))
    xs,ys,ws=[],[],[]
    for data in groups:
        mass=total/(len(groups)*len(data['low']))
        for j in range(4):
            vals,mine=pairs(data,model,j,True)
            n=mine.shape[1]
            y=np.arange(2*n)[:,None]//2==np.arange(n)
            nearest=np.argsort(np.where(y,np.inf,-mine),axis=1,kind='stable')[:,:4]
            w=.5*y+.25*(~y)/(n-1)
            assert not np.take_along_axis(y,nearest,axis=1).any()
            w[np.arange(2*n)[:,None],nearest]+=.25/4
            assert np.allclose(w.sum(1),1)
            xs.append(vals.reshape(-1,9))
            ys.append(y.ravel())
            ws.append(mass*w.ravel())
    x,y,w=np.vstack(xs),np.concatenate(ys),np.concatenate(ws)
    assert np.isclose(w.sum(),total) and np.isclose(w[y].sum(),total*.5)
    sc=StandardScaler().fit(x,sample_weight=w)
    clf=LogisticRegression(C=1,max_iter=500,tol=1e-9).fit(sc.transform(x),y,sample_weight=w)
    assert clf.n_iter_[0]<500
    model['w']=clf.coef_[0]/sc.scale_
    model['b']=clf.intercept_[0]-sc.mean_@model['w']
    assert np.allclose(x@model['w']+model['b'],clf.decision_function(sc.transform(x)))
    return model


def inputs(cat,arm):
    ref=[r['sha256'] for r in panel(cat)]
    with np.load(ROOT/('rug-plane-'+cat+'.npz')) as z:
        assert np.array_equal(z['sha'],ref)
        d={k:z[k][:,int(arm=='quad')].astype(float) for k in ['low','sig','grid']}
    if arm=='upright':
        with np.load(ROOT/('upright-'+cat+'.npz')) as z:
            assert np.array_equal(z['sha'],ref)
            for k in ['low','sig']:
                d[k]=z[k].astype(float)
    return d


def run(arm,fold):
    training,cal,test=[],{},{}
    for cat in CATS:
        d=inputs(cat,arm)
        def get(ids):
            ix=(ids[:,None]*8+np.arange(8)).ravel()
            return {k:v[ix] for k,v in d.items()}
        halves=np.array_split(np.arange(len(d['low'])//8),2)
        held,other=halves[fold],halves[1-fold]
        assert len(held)==SIZES[fold][cat] and len(other)>=33
        training.append(get(other[26:]))
        cal[cat]=get(other[:26])
        test[cat]=get(held)
    model=train(training)
    blocks={k:evaluate(d,model) for k,d in cal.items()}
    gates=gate(sum(blocks.values(),[]))
    for i,cat in enumerate(CATS):
        n=len(training[i]['low'])//8
        for role,group in [('cal',blocks[cat]),('eval',evaluate(test[cat],model))]:
            result=report(arm,role,group,gates)
            if role=='cal':
                assert sum(r['unknown'] for r in result)==0
            else:
                for r in result:
                    key=cat,fold,r['scope'],r['start']
                    assert (r['known'],r['absent'],r['pairs'])==parity[key]
            rows.extend(dict(category=cat,fold=fold,fit_ids=n,hard_fraction=4/(n-1),**r) for r in result)


if __name__=='__main__':
    with threadpool_limits(1):
        ids=[r['spin'] for c in CATS for r in panel(c)[::8]]
        assert len(ids)==len(set(audit_source(ids,table('final-eligible'))))==387
        parity={(r['category'],int(r['fold']),r['scope'],int(r['start'])):
                tuple(int(r[k]) for k in ['known','absent','pairs'])
                for r in table('category-drop') if r['arm']=='excluded'}
        rows=[]
        for arm in ['upright','box','quad']:
            for fold in range(2):
                run(arm,fold)
        assert len(rows)==384
        save(ROOT/'upright-grid.csv',rows)
