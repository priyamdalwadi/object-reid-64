"""Frozen product encoder test. See trendyol.md and run trendyol_extract first."""
from trendyol_extract import manifest,SHA,table
from neighbor_cache import (source_check,split,calibration,threadpool_limits,CATS,run,read,
                            np,ROOT,ANGLES,path,sha256,inputs)
from excluded_cache import check
from excluded_odds import fit,audit,save


class Product:
    def __init__(self):
        self.rows=manifest()
        with np.load(ROOT/'trendyol.npz') as cache:
            assert cache['model']==SHA
            assert np.array_equal(cache['sha'],[r['sha256'] for r in self.rows])
            self.v=cache['vectors']
        assert self.v.shape==(7176,256) and np.allclose(np.linalg.norm(self.v,axis=1),1)

    def inputs(self,d,i):
        assert len(d['low'])==len(i)
        return dict(d,low=self.v[i])

    def reference(self,d,cat):
        ix=np.array([i for i in range(6984,7176) if self.rows[i]['category']==cat])
        assert len(ix)==48
        return self.inputs(d,ix)


def observe(fold,cat,cb,tests,cal,panels):
    blocks=[tests[cat,a] for a in ANGLES]
    out[cat,fold,0]=read(cat,fold)[1]
    out[cat,fold,1]=blocks
    scores={}
    with np.load(inputs(cat,fold)) as old,np.load(path(cat,fold)) as prior:
        for j,(entry,v) in enumerate(zip(cal+[panels[cat,a] for a in ANGLES],cb+blocks)):
            g=old[f'buf{j}']
            assert sha256(g.tobytes()).hexdigest()==prior[f'order{j}']
            b=np.frombuffer(entry[2]['blob'],'u1').reshape(-1,64)
            check(v,len(g))
            assert b.shape==g.shape and np.array_equal(b[:,23:],g[:,23:])
            assert entry[1].shape[1]==1+256+768
            assert np.array_equal(entry[2]['query'][:,192:],old[f'q{j}'][:,192:320])
            scores[f'order{j}']=sha256(b.tobytes()).hexdigest()
            for k,x in enumerate(v):
                scores[f'v{j}_{k}']=x
    fit(cat,fold,records,(cb,blocks))
    np.savez(ROOT/f'trendyol-{cat}-{fold}.npz',model=SHA,**scores)
    save(ROOT/'trendyol.csv',records)


if __name__=='__main__':
    records,out=[],{}
    with threadpool_limits(1):
        source_check()
        fam=split()[1][:,80:].ravel()
        product=Product()
        expand=calibration(product)
        for cat in CATS:
            run(cat,expand,fam,{},[],observe,adapter=product)
        assert len(records)==128
        audit(out,'trendyol',(0,1))
