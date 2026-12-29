"""From CameraLab after neighbor_cache."""
from neighbor_profile import (defaultdict,CATS,read,np,ROOT,threadpool_limits,path,inputs,
                              sha256,table,audit,save,fusion)
from gallery_density import density


class Model:
    arms=(1,4)

    def __init__(self,cat,fold):
        self.key=dict(category=cat,fold=fold)
        with np.load(inputs(cat,fold)) as z,np.load(path(cat,fold)) as base:
            blocks=[]
            for j in range(28):
                blob=z[f'buf{j}'].tobytes()
                assert sha256(blob).hexdigest()==base[f'order{j}']
                blocks.append(density((None,None,dict(blob=blob))))
        train=np.stack(blocks[:24])
        assert train.shape==(24,40)
        self.d=train.ravel()
        med,q95,maximum=np.quantile(self.d,[.5,.95,1])
        for i,x in enumerate([self.d]+[train[k::6].ravel() for k in range(6)]+[np.concatenate(blocks[24:])]):
            overlap.append(dict(self.key,panel=['cal','chair0','chair1','chair2','table','sofa','lamp','eval'][i],
                galleries=len(x),minimum=x.min(),q25=np.quantile(x,.25),median=np.median(x),
                q75=np.quantile(x,.75),q95=np.quantile(x,.95),maximum=x.max(),below_med=(x<med).sum(),
                above95=(x>q95).sum(),above_max=(x>maximum).sum()))

    def train(self,x,y,ids,width):
        if width==1:
            return fusion.training(x,y,ids,8)
        groups=np.maximum(ids//40-2,0)
        def fit(j):
            mask=groups!=j
            assert np.array_equal(mask,mask[::80].repeat(80))
            d=self.d[mask[::80]]
            t=np.quantile(d,.75)
            a,b,i=x[mask],y[mask],ids[mask]
            counts=np.bincount(2*i+b,minlength=480).reshape(240,2)
            orig=1/(counts[i,b]*(counts>0).sum(1)[i])
            w=orig*np.where(d>=t,4.,1.).repeat(80)
            w*= (np.bincount(b,orig)/np.bincount(b,w))[b]
            assert np.allclose(np.bincount(b,w),np.bincount(b,orig))
            mass=np.bincount(i,w)
            shares=np.bincount(groups[mask],w,minlength=4)/w.sum()
            stats.append(dict(self.key,omit=j,cutoff=t,up=(d>=t).sum(),galleries=len(d),
                spins=(mass>0).sum(),effective=w.sum()**2/(mass@mass),
                chair=shares[0],table=shares[1],sofa=shares[2],lamp=shares[3]))
            sc=fusion.StandardScaler().fit(a,sample_weight=w)
            lr=fusion.LogisticRegression(C=1,max_iter=500,tol=1e-9)
            lr.fit(sc.transform(a),b,sample_weight=w)
            assert lr.n_iter_[0]<500
            return lambda v:lr.decision_function(sc.transform(v))
        pred=np.full(len(y),np.nan)
        for j in range(4):
            keep=groups==j
            pred[keep]=fit(j)(x[keep])
        assert np.isfinite(pred).all()
        return pred,fit(-1)


if __name__=='__main__':
    out,stats,overlap=defaultdict(list),[],[]
    fusion.rows,fusion.audit=[],[]
    prior=table('excluded-fusion')
    with threadpool_limits(1):
        for cat in CATS:
            for fold in range(2):
                fusion.study(cat,fold,None,out,Model(cat,fold))
                for a,b in zip(fusion.rows[-16:-8],fusion.rows[-8:]):
                    ref,=[r for r in prior if r['width']=='8' and all(r[k]==str(a[k]) for k in
                          ['category','fold','start','scope'])]
                    assert all(str(a[k])==ref[k] for k in ['correct','unknown','wrong','false_pairs','eligible'])
                    assert all(a[k]==b[k] for k in ['false_pairs','eligible','known','absent'])
                for a,b in zip(out[cat,fold,1],out[cat,fold,4]):
                    assert np.array_equal(a[0],b[0])
                print(cat,fold,flush=True)
        for name,rows in [('dense-fit',fusion.rows),('dense-fit-audit',fusion.audit),
                          ('dense-fit-weights',stats),('dense-fit-overlap',overlap)]:
            save(ROOT/(name+'.csv'),rows)
        audit(out,'dense-fit',Model.arms)
