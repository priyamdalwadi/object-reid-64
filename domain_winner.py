"""CameraLab after survivor and domain_fold."""
from survivor import (head,split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    threadpool_limits,rotate,ANGLES,csv,LogisticRegression,defaultdict)
from sklearn.ensemble import HistGradientBoostingClassifier
import hashlib


def samples(items):
    xx,yy,ww=[],[],[]
    for v,_,_,right,probe,_ in items:
        n=len(v)
        assert n>22 and (np.bincount(probe.ravel())==2*n).all()
        w=np.full(probe.shape,18/40/(2*n-44))
        w[:,:44]=1/80
        assert np.allclose(np.bincount(probe.ravel(),weights=w.ravel()),1)
        xx.append(v.reshape(-1,17))
        yy.append(np.pad(right,((0,0),(0,2*n-44))).ravel())
        ww.append(w.ravel())
    w=np.concatenate(ww)
    return np.vstack(xx),np.concatenate(yy),w*(240/w.sum())


def learn(items,cal,source):
    x,y,w=samples(items)
    if source:
        assert len(y)==76800 and y.sum()==42186 and np.allclose(w,1/320)
        w[:]=1/320
    scale=StandardScaler().fit(x,sample_weight=None if source else w)
    result={}
    for name,k in [('lr2',2),('lr17',17),('trees',17)]:
        clf=(HistGradientBoostingClassifier(max_depth=3,max_iter=80,learning_rate=.08,
            min_samples_leaf=40,l2_regularization=1,random_state=2026,early_stopping=False)
            if name=='trees' else LogisticRegression(C=1,max_iter=2000,tol=1e-10))
        clf.fit(scale.transform(x)[:,:k],y,sample_weight=w)
        assert clf.n_iter_==80 if name=='trees' else clf.n_iter_[0]<2000
        def confidence(v,k=k,clf=clf):
            a=scale.transform(v.reshape(-1,17))[:,:k]
            c=clf.decision_function(a).reshape(v.shape[:2])
            return np.where(v[:,:,1]>0,c,-np.inf)
        h=np.nextafter(max(confidence(v)[:,44:].max() for v,*_ in cal),np.inf)
        assert np.isfinite(h)
        result[name]=confidence,h
    return result


def outcome(block,fn,h,t,n):
    v,s,m,right,probe,_=block
    valid=np.where(v[:,:,0]>=t,fn(v),-np.inf)
    accept=valid[:n]>=h
    hit=accept[:,:44]&right[:n]
    err=accept[:,44:]
    counts=dict(correct=hit.sum(),known=hit.size,plus=hit[:,::2].sum(),minus=hit[:,1::2].sum(),
        rank=right[:n].sum(),wrong=(accept[:,:44]&~right[:n]).sum(),
        unknown=err.sum(),absent=err.size,ever=len(set(probe[:n,44:][err])),
        false_pairs=(s[:n][m[:n]]>=t).sum(),pairs=m[:n].sum())
    return counts,(valid[:,:44][right],valid[:,44:].ravel(),right.size)


def main():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    ob=read('pose-fold')
    refs=[ref for i,cat,ref,d,_ in datasets() if i>=6]
    assert len(refs)==4 and all(len(v['low'])==48 for v in refs)
    with (ROOT/'fixed-coverage.csv').open() as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==8 and all(r['single']==r['n'] for r in audit)
    source=[]
    for omit in [[0,1,2],[3],[4],[5]]:
        keep=np.setdiff1d(np.arange(6),omit)
        assert not set(fam[keep,:40].ravel())&set(fam[omit,:40].ravel())
        run=head(fetch(order[keep,:40]),refs)
        for i in omit:
            for angle in ANGLES:
                d=subset(ob,slice(160*i,160*i+160)) if angle%90 else fetch(order[i,:40])
                source.append(run(rotate(d,angle)))
    run=head(fetch(order[:,:40]),refs)
    cal=[run(fetch(ix[40:80])) for ix in order]
    p=np.concatenate([s[m] for _,s,m,*_ in cal])
    assert len(p)==411840
    t=np.nextafter(np.sort(p)[-1442],np.inf)
    assert (p>=t).sum()<=1441
    control=learn(source,cal,True)
    archive=[r for r in table('survivor') if r['pct']=='100']
    def verify(cat,a,d):
        block=run(d)
        for k in [2,17]:
            fn,h=control['lr'+str(k)]
            for scope,n in [('first',1),('all',len(block[0]))]:
                counts,_=outcome(block,fn,h,t,n)
                ref,=[r for r in archive if r['width']==str(k) and r['category']==cat and
                      r['start']==str(a) and r['scope']==scope]
                assert all(str(val)==ref[key] for key,val in counts.items())
                assert t==float(ref['t']) and h==float(ref['h'])
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        verify(cat,0,fetch(order[i,80:]))
    ob=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    panels={}
    for i,cat,_,d,_ in datasets():
        if i<6:
            continue
        ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
        names=[manifest[j]['spin'] for j in ix[::4]]
        assert len(names)==len(clean[cat])==len(set(names))
        idx=sorted(range(len(names)),key=lambda j:hashlib.sha256(('domain-v1/'+names[j]).encode()).digest())
        for angle in ANGLES:
            view=rotate(subset(ob,ix) if angle%90 else d,angle)
            verify(cat,angle,view)
            panels[cat,angle]=view,idx
    halves=[{},{}]
    for key,(view,idx) in panels.items():
        parts=np.array_split(idx,2)
        assert not set(parts[0])&set(parts[1])
        for fold,take in enumerate(parts):
            halves[fold][key]=run(subset(view,(4*take[:,None]+np.arange(4)).ravel()))
    rows,diag=[],[]
    for fold in range(2):
        adapted=learn(halves[1-fold].values(),cal,False)
        for label,models in [('source',control),('target',adapted)]:
            for name,(fn,h) in models.items():
                budget=[]
                for (cat,angle),block in halves[fold].items():
                    for scope,n in [('first',1),('all',len(block[0]))]:
                        counts,record=outcome(block,fn,h,t,n)
                        rows.append(dict(fold=fold,training=label,model=name,category=cat,start=angle,
                                         scope=scope,t=t,h=h,**counts))
                    budget.append(record)
                good,bad,size=zip(*budget)
                a,b=np.concatenate(good),np.concatenate(bad)
                cut=np.sort(b)[-1-(len(b)-1)//100]
                assert (b>cut).sum()*100<len(b)
                diag.append(dict(fold=fold,training=label,model=name,correct=(a>cut).sum(),
                                 known=sum(size),unknown=(b>cut).sum(),absent=len(b)))
    assert len(rows)==384
    for i in range(0,384,192):
        for j in range(32):
            for key in ['rank','false_pairs','pairs','known','absent']:
                assert len({r[key] for r in rows[i+j:i+192:32]})==1
    save(ROOT/'domain-winner.csv',rows)
    save(ROOT/'domain-winner-budget.csv',diag)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
