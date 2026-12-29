"""Local cache of replay inputs only, no additional enrollment state."""
from excluded_cache import (source_check,split,calibration,threadpool_limits,CATS,run,read,
                            np,ROOT,ANGLES,path,sha256,VERSION)
from aspect_byte import Short


class Capture(Short):
    def add(self,entry,d,*args):
        super().add(entry,d,*args)
        entry[2]['side']=d['lab'][1::2,:16].astype(float)


def inputs(cat,fold):
    return ROOT/f'profiles-{VERSION}-{cat}-{fold}.npz'


def observe(fold,omit,cb,tests,cal,panels):
    base,prior=read(omit,fold)
    out={}
    with np.load(path(omit,fold),allow_pickle=False) as z:
        for j,(a,b,entry) in enumerate(zip(base+prior,cb+[tests[omit,k] for k in ANGLES],
                                           cal+[panels[omit,k] for k in ANGLES])):
            assert all(np.array_equal(x,y) for x,y in zip(a,b))
            _,x,y=entry
            blob=y['blob']
            assert sha256(blob).hexdigest()==z[f'order{j}']
            out[f'buf{j}']=np.frombuffer(blob,'u1').reshape(-1,64)
            out[f'q{j}']=np.column_stack([y['query'],y['side'],x[:,0]/np.log(2)])
            assert out[f'q{j}'].shape==(2*len(a[0]),337)
    np.savez(inputs(omit,fold),**out)
    print(omit,fold,'scores and fingerprints match',flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        source_check()
        fam=split()[1][:,80:].ravel()
        expand=calibration()
        for cat in CATS:
            run(cat,expand,fam,{},[],observe,matcher=Capture())
