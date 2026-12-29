"""Local development scores only. Run from CameraLab."""
from category_drop import (CATS,SIZES,source_check,split,run,calibration,grouped,table,
                           np,ROOT,threadpool_limits)
from hashlib import sha256
from pathlib import Path

VERSION='4afb3cd'
ANGLES=(0,45,90,135)


def path(cat,fold):
    return ROOT/f'excluded-{VERSION}-{cat}-{fold}.npz'


def check(v,n):
    s,m,c,right,probe=v
    assert s.shape==(n,2*n,22) and np.isfinite(s).all() and np.isfinite(c).all()
    ids=(np.arange(n)[:,None]+np.arange(n))%n
    assert np.array_equal(probe,np.repeat(ids,2,axis=1))
    assert np.array_equal(m,probe[:,:,None]!=ids[:,None,:22])
    assert np.all(np.diff(np.sort(s,axis=2)[:,:,-2:],axis=2)>0)
    assert np.array_equal(right,s[:,:44].argmax(2)==np.arange(44)//2)


def persist(fold,omit,cb,tests,cal,panels):
    out=dict(version=VERSION,cat=omit,fold=fold)
    assert len(cal)==len(cb)==24
    for i,(v,entry) in enumerate(zip(cb+[tests[omit,a] for a in ANGLES],
                                      cal+[panels[omit,a] for a in ANGLES])):
        n=40 if i<24 else SIZES[fold][omit]
        check(v,n)
        blob=entry[2]['blob']
        assert len(blob)==64*n
        out[f'order{i}']=sha256(blob).hexdigest()
        for j,x in enumerate(v):
            out[f'v{i}_{j}']=x
    np.savez(path(omit,fold),**out)
    print(omit,fold,'cached',flush=True)


def read(cat,fold):
    with np.load(path(cat,fold),allow_pickle=False) as z:
        assert z['version']==VERSION and z['cat']==cat and z['fold']==fold
        blocks=[]
        for i in range(28):
            v=tuple(z[f'v{i}_{j}'] for j in range(5))
            check(v,40 if i<24 else SIZES[fold][cat])
            blocks.append(v)
        return blocks[:24],blocks[24:]


if __name__=='__main__':
    with threadpool_limits(1):
        source_check()
        fam=split()[1][:,80:].ravel()
        expand=calibration()
        for cat in CATS:
            run(cat,expand,fam,{},[],persist)
