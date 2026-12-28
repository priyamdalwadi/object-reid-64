"""Independent reference normalization. Run in CameraLab."""
import hashlib
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from pairwise import Engine, decode, components, run_task, TASKS, save


def normalize(raw, cohort):
    return (raw-cohort.mean(axis=-1))/np.maximum(cohort.std(axis=-1),1e-6)


def main(root):
    digest = hashlib.sha256(Path('features/live_banks.npz').read_bytes()).hexdigest()
    assert digest=='6699124d0c1f0929f06bdf5568c96295484b18e696fd573dfd06f8cb78c17815'
    engine = Engine()
    print('Shared bank bytes',sum(u.nbytes+v.nbytes for u,v in engine.refs))
    elapsed = []

    def extended(engine,view,gallery):
        original = components(engine,view,gallery)
        start = perf_counter()
        signs = decode(np.stack(gallery)[:,:48])
        terms = []
        for i,sl in enumerate((slice(0,256),slice(256,384))):
            q = view[i]@engine.proj[i]
            q /= np.abs(q).sum()
            qc,rc = [],[]
            for u,v in engine.refs:
                block = u[:,sl]
                ref = block/np.abs(block).sum(1,keepdims=True)
                qc.append(q@v[:,sl].T)
                rc.append(signs[:,sl]@ref.T)
            raw = original[:,i]
            terms.append(.5*(normalize(raw,np.concatenate(qc))+
                             normalize(raw,np.hstack(rc))))
        elapsed.append(perf_counter()-start)
        return np.column_stack([original[:,:5],*terms,original[:,-1]])

    rows,results = [],[]
    for task in TASKS:
        elapsed.clear()
        a,b = run_task(engine,root,*task,feature_fn=extended,models=[('seven',7)])
        print('Median added CPU ms',1000*np.median(elapsed),flush=True)
        rows.extend(a)
        results.extend(b)
    save(root/'normalized-folds.csv',rows)
    save(root/'normalized-results.csv',results)


if __name__=='__main__':
    with threadpool_limits(1):
        main(Path(sys.argv[1]))
