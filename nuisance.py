"""Reference-only projection of within-object variations."""
from factors import (enroll,compare,profiles,fit_scores,simulate,report,adjust,
                     np,BASE,ROOT,save,csv,threadpool_limits,subset,datasets)


def basis(x):
    assert len(x)==48
    a=x.astype(float).copy()
    for j in range(2):
        a[j::2]-=a[j::2].mean(0)
    y=a.reshape(12,4,-1)
    y-=y.mean(1,keepdims=True)
    _,s,v=np.linalg.svd(y.reshape(48,-1),full_matrices=False)
    n=min(35,int(sum(s>1e-6*s[0])))
    return v[:n].astype('f')


def transform(ref,d,n,strength):
    changed=d.copy()
    logs=[]
    for key in ['low','sig']:
        v=basis(ref[key])
        b=v[:n].copy()
        data=d[key].copy()
        for j in range(2):
            mu=ref[key][j::2].mean(0)
            x=data[j::2]-mu
            if n:
                data[j::2]-=strength*((x@b.T)@b)
            y=data[j::2]-mu
            norms=np.linalg.norm(y,axis=1)
            logs.append(dict(branch=key,role=j,rank=len(v),used=len(b),
                             shared_bytes=b.nbytes if j==0 else 0,
                             discarded=1-(y*y).sum()/(x*x).sum(),
                             min_norm=norms.min(),median_norm=np.median(norms)))
        changed[key]=data
    return changed,logs


def encode_panel(ref,d,p):
    m,blob,pad=enroll(ref,subset(d,slice(0,None,2)),p[::2])
    x=compare(m,pad,subset(d,slice(1,None,2)),p[1::2],'control')
    return adjust(x,blob,2,0)


def verify(results,name,source):
    old={(r['scope'],r['panel']):r for r in csv.DictReader((BASE/source).open()) if r['mode']==name}
    assert len(results)==len(old)==22
    for r in results:
        previous=old[r['scope'],str(r['panel'])]
        for key in list(r)[4:]:
            assert r[key]==int(previous[key]),(r,key,previous[key])


def evaluate(mode,panels):
    rows=[]
    for i,c,s,t,h in fit_scores(panels):
        rr,_,_=simulate(s,i,c,t,h)
        rows.extend(dict(mode=mode,t=t,h=h,**r) for r in rr)
    return rows,report(rows)


def run():
    cache=np.load(ROOT/'signed.npz')
    bank=[(i,c,ref,d,profiles(z,cache['arr_'+str(i)])) for i,c,ref,d,z in datasets()]
    out=[]
    detail=[]
    audit=[]
    for n,strength in [(0,0)]+[(a,b) for a in [4,12,35] for b in [.5,1]]:
        mode=f'project{n}x{strength}'
        panels=[]
        for i,c,ref,d,p in bank:
            transformed,logs=transform(ref,d,n,strength)
            x=encode_panel(ref,transformed,p)
            panels.append((i,c,x))
            for row in logs:
                audit.append(dict(mode=mode,panel=i,category=c,**row,
                                  saturated=(abs(x[:,:,int(row['branch']=='sig')])>=1).mean()))
        rows,results=evaluate(mode,panels)
        if n==0:
            verify(results,'N2P0','factor-summary.csv')
        detail.extend(rows)
        out.extend(results)
    for name,data in [('summary',out),('shifts',detail),('audit',audit)]:
        save(ROOT/('nuisance-'+name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
