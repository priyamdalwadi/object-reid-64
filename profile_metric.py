from nuisance import (np,ROOT,save,threadpool_limits,subset,datasets,
                      profiles,enroll,compare,adjust,evaluate,verify)
from scipy.linalg import solve_triangular


def reference_colors():
    from signed_extract import extract,ThreadPoolExecutor,cv2
    from reference_quantiles import groups,BASE,csv,CATS
    cv2.setNumThreads(1)
    old={}
    for name in ['quarter-known','quarter-absent','transfer-sample','opposite']:
        for r in csv.DictReader((BASE/(name+'.csv')).open()):
            old[r['spin'],int(r['degrees'])]=r
    refs=[[old[k,i] for k in g[-12:] for i in (0,90,180,270)] for g in groups()]
    new=list(csv.DictReader((BASE/'final-eligible.csv').open()))
    for c in CATS:
        refs.append([r for r in new if r['category']==c and r['role']=='ref'])
    out=[]
    with ThreadPoolExecutor(6) as pool:
        for rows in refs:
            assert len(rows)==48 and len({r['spin'] for r in rows})==12
            assert all(int(r['degrees'])==i%4*90 for i,r in enumerate(rows))
            out.append(np.stack(list(pool.map(extract,rows))))
    np.save(ROOT/'reference-signed.npy',np.stack(out))


def decode(blob):
    r=np.frombuffer(blob,'u1').reshape(-1,64)
    return np.concatenate([r[:,32:48].reshape(-1,4,4),r[:,48:56].reshape(-1,4,2)],axis=2).reshape(-1,24)


def input_bank():
    refz=np.load(ROOT/'reference-quantiles.npy')
    refv=np.load(ROOT/'reference-signed.npy')
    cache=np.load(ROOT/'signed.npz')
    for i,c,ref,d,z in datasets():
        p=profiles(z,cache['arr_'+str(i)])
        setup=profiles(refz[i],refv[i])
        assert (p>0).all() and (setup>0).all()
        _,ref_blob,_=enroll(ref,subset(ref,slice(0,None,2)),setup[::2])
        residual=setup[1::2].reshape(24,24).astype(float)-decode(ref_blob).repeat(2,0)
        m,blob,pad=enroll(ref,subset(d,slice(0,None,2)),p[::2])
        raw=compare(m,pad,subset(d,slice(1,None,2)),p[1::2],'control')
        x=adjust(raw,blob,2,0)
        diff=p[1::2].reshape(-1,24).astype(float)[:,None]-decode(blob)[None]
        assert np.allclose(np.log1p(abs(diff.reshape(*diff.shape[:2],4,6)).mean(2)),x[:,:,2:])
        yield i,c,x,residual,diff


def metric(setup,queries,log,shrink):
    def transform(v):
        return np.sign(v)*np.log1p(abs(v)) if log else v
    u=transform(setup)
    mu=u.mean(0)
    cov=(u-mu).T@(u-mu)/len(u)
    var=np.log(2)**2 if log else 1.
    reg=shrink*np.diag(cov.diagonal())+(1-shrink)*cov+var*np.eye(24)
    chol=np.linalg.cholesky(reg)
    v=transform(queries)-mu
    y=solve_triangular(chol,v.reshape(-1,24).T,lower=True)
    return np.log1p((y*y).mean(0)).reshape(v.shape[:2])


def run():
    bank=list(input_bank())
    summary=[]
    detail=[]
    for mode in ['control','rawdiag','rawshrink','logdiag','logshrink']:
        panels=[]
        for i,c,x,u,v in bank:
            if mode!='control':
                f=metric(u,v,mode.startswith('log'),1 if mode.endswith('diag') else .75)
                assert np.isfinite(f).all()
                x=np.dstack([x,f])
            panels.append((i,c,x))
        rows,results=evaluate(mode,panels)
        if mode=='control':
            verify(results,'N2P0','factor-summary.csv')
        summary.extend(results)
        detail.extend(rows)
    save(ROOT/'profile-metric-summary.csv',summary)
    save(ROOT/'profile-metric-shifts.csv',detail)


if __name__=='__main__':
    import sys
    if '--extract' in sys.argv:
        reference_colors()
    with threadpool_limits(1):
        run()
