"""Run from CameraLab after neighbor_cache."""
from view_cues import cues, np, CATS, ROOT, read, inputs, path, sha256, save, threadpool_limits, ANGLES
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def data(v,g,q):
    s,m,_,_,probe=v
    n=len(g)
    idx=2*probe+np.arange(2*n)%2
    ids=(np.arange(n)[:,None]+np.arange(22))%n
    sig,_,aspect,_=cues(g,q)
    a=np.stack([s]+[sig[k][idx[:,:,None],ids[:,None,:]]
                    for k in ('dino','sig','lab','edge')],3)
    miss=~np.isfinite(a).all(3)
    a=np.nan_to_num(a)
    d=q[idx,-1,None]-aspect[ids][:,None,:]
    pos,neg=np.maximum(d,0),np.maximum(-d,0)
    thin=2*(q[idx,-1]<-1)+(aspect[probe]<-1)
    return np.concatenate([a,miss[...,None],pos[...,None],neg[...,None],
                           a*pos[...,None],a*neg[...,None]],3),thin


def fit(x,y):
    # 40 spins per panel, 4 starts, 22 positive exposures per probe.
    weight=np.where(y,0.5/176,0.5/(4*2*40*22-176))
    assert np.isclose(weight.sum(),len(x)/7040)
    sc=StandardScaler().fit(x,sample_weight=weight)
    lr=LogisticRegression(C=1,max_iter=400,tol=1e-8)
    lr.fit(sc.transform(x),y,sample_weight=weight)
    assert lr.n_iter_[0]<400
    w=lr.coef_[0]/sc.scale_
    return lambda a:a@w+(lr.intercept_[0]-sc.mean_@w)


def decide(s,t,h):
    best=s.argmax(-1)
    top=s.max(-1)
    gap=top-np.partition(s,-2,axis=-1)[...,-2]
    return best,top,gap,(top>=t)&(gap>h)


def study(cat,fold):
    cal,test=read(cat,fold)
    with np.load(inputs(cat,fold)) as z,np.load(path(cat,fold)) as base:
        blocks=[]
        for j,v in enumerate(cal+test):
            g=z[f'buf{j}']
            assert g.nbytes==64*len(g) and sha256(g.tobytes()).hexdigest()==base[f'order{j}']
            blocks.append(data(v,g,z[f'q{j}']))
    x=np.stack([b[0] for b in blocks[:24]])
    m=np.stack([v[1] for v in cal])
    ids=np.stack([v[-1]+40*(j%6) for j,v in enumerate(cal)])
    group=np.maximum(np.arange(24)%6-2,0)
    assert (np.bincount(np.broadcast_to(ids[...,None],m.shape)[~m])==176).all()
    calibration_mask=m
    old={}
    for width in (8,18):
        m=calibration_mask
        key=dict(category=cat,fold=fold,width=width)
        a=np.ascontiguousarray(x[...,:width])
        def train(mask):
            return fit(a[mask].reshape(-1,width),~m[mask].ravel())
        cross=np.full(m.shape,np.nan)
        for j in range(4):
            cross[group==j]=train(group!=j)(a[group==j])
        assert np.isfinite(cross).all()
        model=train(group>=0)
        p=cross[m]
        limit=len(p)//1000
        t=np.nextafter(np.partition(p,-limit-1)[-limit-1],np.inf)
        _,top,gap,_=decide(cross,t,0)
        peak=np.full(240,-np.inf)
        mask=m.all(-1)&(top>=t)
        np.maximum.at(peak,ids[mask],gap[mask])
        h=np.sort(peak)[-3]
        for role,s in [('cross',cross),('refit',model(a))]:
            best,_,_,ok=decide(s,t,h)
            err=ok&m.all(-1)
            distinct=len(np.unique(ids[err]))
            if role=='cross':
                assert distinct<=2 and (s[m]>=t).sum()<=limit
            audit.append(dict(key,role=role,t=t,h=h,distinct=distinct,unknown=err.sum(),
                false_pairs=(s[m]>=t).sum(),correct=(ok&~np.take_along_axis(m,best[...,None],-1)[...,0]).sum()))
        for start,v,(mats,thin) in zip(ANGLES,test,blocks[24:]):
            s=model(mats[...,:width])
            m=v[1]
            best,top,gap,ok=decide(s,t,h)
            absent=m.all(-1)
            lead=~np.take_along_axis(m,best[...,None],-1)[...,0]
            hit,err=ok&lead,ok&absent
            if width==8:
                old[start]=best,hit,err
            prev,good,bad=old[start]
            for scope,n in [('first',1),('all',len(s))]:
                for level in [-1,0,1,2,3]:
                    sel=(thin==level) if level>=0 else np.ones_like(ok)
                    sel[n:]=False
                    def count(mask):
                        return (sel&mask).sum()
                    rows.append(dict(key,start=start,scope=scope,thin=level,
                        known=count(~absent),rank=count(lead),correct=count(hit),
                        wrong=count(ok&~lead&~absent),absent=count(absent),unknown=count(err),
                        pairs=m[sel].sum(),false_pairs=((s>=t)&m)[sel].sum(),
                        switched=count(prev!=best),gained=count(hit&~good),lost=count(good&~hit),
                        added=count(err&~bad),prevented=count(bad&~err)))


if __name__=='__main__':
    rows,audit=[],[]
    with threadpool_limits(1):
        for cat in CATS:
            for fold in range(2):
                study(cat,fold)
                print(cat,fold,flush=True)
    save(ROOT/'aspect-hinge.csv',rows)
    save(ROOT/'aspect-hinge-audit.csv',audit)
