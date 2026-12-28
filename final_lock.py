from reference import setup,threadpool_limits,LABELS,gates,save,ROOT,np
from quarter_final import digest


if __name__=='__main__':
    with threadpool_limits(1):
        trained,predict=setup()
        mode='mad'
        h=.5
        mats=sum([predict(set(LABELS)-{c},c,mode) for c in LABELS],[])
        t,g=gates(mats,h)
        path=ROOT/'final-fit.npz'
        np.savez(path,**trained(tuple(LABELS)))
        row=dict(mode=mode,h=h,raw=t,winner=g,sha=digest(path),base=digest(ROOT/'log-base.npz'))
        print(row)
        save(ROOT/'final-lock.csv',[row])
