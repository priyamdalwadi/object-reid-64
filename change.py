"""One observation per physical object. No model fitting."""
from invariant import np,BASE,ROOT,save,csv,threadpool_limits,normalize
from turn_input import load,development_ids


def measures(data,masks,good):
    n=len(good)
    out={}
    def add(key,front,sides):
        out[key+'_front']=front
        out[key+'_side']=sides.mean(1)
        out[key+'_asymmetry']=abs(sides[:,0]-sides[:,1])

    def distance(key,x):
        x=x.astype(float).reshape(n,4,-1)
        e=x[:,::2]
        add(key,abs(e[:,0]-e[:,1]).mean(1),
            abs(x[:,1::2]-e.mean(1,keepdims=True)).mean(2))

    distance('width',np.log(masks.any(2).sum(2).clip(1)))
    distance('area',np.log(masks.sum((2,3)).clip(1)))
    v=data['v'].reshape(n,4,6)
    distance('height',v[:,:,1]-v[:,:,0])
    distance('fill',v[:,:,2:])
    p=data['p'][:,[0,3]]
    for key,cols in [('light',[0]),('texture',[2,3]),('color',[1,4,5])]:
        distance(key,p[:,:,cols])
    for key in ['low','sig']:
        x=normalize(data[key].reshape(n,4,-1).astype(float))
        e=normalize(x[:,::2].mean(1))
        add(key,1-(x[:,0]*x[:,2]).sum(1),1-(x[:,1::2]*e[:,None]).sum(2))
        rival=[]
        for i in range(n):
            panel=i//140*140
            galleries=panel+(i-panel-np.arange(22)[:,None]+np.arange(22))%140
            sim=e[galleries]@e[i]
            sim[(galleries==i)|~good[galleries]]= -np.inf
            rival.append(sim.max(1).mean())
        out[key+'_rival']=np.array(rival)
    return out


def run():
    data=dict(np.load(ROOT/'native-image.npz'))
    ids=data['ids'].ravel()
    assert set(ids)==set(development_ids()) and len(ids)==420
    assert np.array_equal(ids,np.load(ROOT/'physical.npz')['ids'].ravel())
    raw=list(csv.DictReader((BASE/'failure-slots.csv').open()))
    assert len(raw)==840
    valid=data['valid'].reshape(420,4)
    good=valid[:,::2].all(1)
    _,masks=load(ids)
    feats=measures(data,masks,good)
    groups=[]
    for j in range(len(ids)):
        pair=raw[2*j:2*j+2]
        assert [(int(r['panel']),int(r['slot']),int(r['angle'])) for r in pair]==[(j//140,j%140,k) for k in (90,270)]
        hits=sum(int(r['hit']) for r in pair)
        missing=sum(int(r['invalid']) for r in pair)
        assert missing==44-22*good[j]*valid[j,1::2].sum()
        groups.append('unusable' if missing==44 else 'partial' if missing else
                      'never' if hits==0 else 'always' if hits==44 else 'mixed')
    groups=np.array(groups)
    summary=[]
    outcomes=[]
    for panel in [0,1,2,'pooled']:
        sel=np.ones(420,bool) if panel=='pooled' else np.arange(420)//140==panel
        for group in ['never','mixed','always','partial','unusable']:
            take=sel&(groups==group)
            block=[r for r,use in zip(raw,take.repeat(2)) if use]
            counts={k:sum(int(r[k]) for r in block) for k in ['hit','invalid','misrank','raw','confidence','unknown','targeted']}
            outcomes.append(dict(panel=panel,group=group,objects=take.sum(),**counts))
        for name,x in feats.items():
            row=dict(panel=panel,metric=name)
            for group in ['never','mixed','always']:
                vals=x[sel&(groups==group)]
                assert np.isfinite(vals).all()
                row[group]=len(vals)
                for label,q in [('q25',.25),('median',.5),('q75',.75)]:
                    row[group+'_'+label]=np.quantile(vals,q) if len(vals) else ''
            delta=x[sel&(groups=='never')][:,None]-x[sel&(groups=='always')][None,:]
            row['auc']=((delta>0)+.5*(delta==0)).mean() if delta.size else ''
            summary.append(row)
    save(ROOT/'change-summary.csv',summary)
    save(ROOT/'change-outcomes.csv',outcomes)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
