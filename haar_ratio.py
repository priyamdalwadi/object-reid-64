"""Run after haar_extract and neighbor_cache from CameraLab."""
from haar_extract import rows as manifest
from neighbor_cache import (source_check,split,calibration,threadpool_limits,CATS,run,read,
                            np,ROOT,ANGLES,path,sha256,inputs)
from segment import decode
from excluded_cache import check
from excluded_odds import fit,audit,save


class Ratio:
    def __init__(self):
        with np.load(ROOT/'haar.npz') as cache:
            assert np.array_equal(cache['sha'],[r['sha256'] for r in manifest()])
            self.codes=cache['tex']

    def inputs(self,d,i):
        lab=d['lab'].copy()
        assert np.array_equal(lab[:,3:16:4]>0,self.codes[i]>0)
        lab[:,3:16:4]=self.codes[i]
        return dict(d,lab=lab)

    def reference(self,d,cat):
        # References contribute to the neural metric only.
        return d


def observe(fold,cat,cb,tests,cal,panels):
    blocks=[tests[cat,a] for a in ANGLES]
    out[cat,fold,0]=read(cat,fold)[1]
    out[cat,fold,1]=blocks
    with np.load(inputs(cat,fold)) as old,np.load(path(cat,fold)) as prior:
        for j,(entry,v) in enumerate(zip(cal+[panels[cat,a] for a in ANGLES],cb+blocks)):
            g=old[f'buf{j}']
            assert sha256(g.tobytes()).hexdigest()==prior[f'order{j}']
            b=np.frombuffer(entry[2]['blob'],'u1').reshape(-1,64)
            check(v,len(g))
            cols=np.r_[0:24,32:48,48:64]
            cols=cols[(cols<48)|(cols%4!=3)]
            assert b.shape==g.shape and np.array_equal(b[:,cols],g[:,cols])
            def color(buf):
                return decode(buf[:,24:32]).reshape(-1,4,4)[:,:,:3].reshape(-1,12)
            u,z=color(b),color(g)
            assert np.all((u==z).all(1)|(u==-z).all(1))
    fit(cat,fold,records,(cb,blocks))
    save(ROOT/'haar-ratio.csv',records)


if __name__=='__main__':
    records,out=[],{}
    with threadpool_limits(1):
        source_check()
        fam=split()[1][:,80:].ravel()
        ratio=Ratio()
        expand=calibration(ratio)
        for cat in CATS:
            run(cat,expand,fam,{},[],observe,adapter=ratio)
        assert len(records)==128
        audit(out,'haar-ratio',(0,1))
