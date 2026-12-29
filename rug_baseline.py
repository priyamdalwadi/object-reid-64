"""Replay original fold 0 on calibration only."""
from blend_transfer import run,read,subset,np,ROOT,save,threadpool_limits
from rug_report import report,gate


class Finished(Exception):
    pass


def compare(fold,sample,infer,t,h):
    assert fold==0
    d=read('rug-baseline-cal')
    d['lab']=np.column_stack([d['lab'],np.load(ROOT/'rug-cal-size.npy')])
    ix=np.arange(320).reshape(40,8)
    blocks=[infer(sample(subset(d,ix[:,(j+2*np.arange(4))%8].ravel()),blind=True)) for j in range(4)]
    rows=report('frozen','cal',blocks,(t,h))+report('recal','cal',blocks,gate(blocks))
    save(ROOT/'rug-baseline.csv',rows)
    raise Finished


if __name__=='__main__':
    with threadpool_limits(1):
        try:
            run(compare)
        except Finished:
            pass
