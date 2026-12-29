"""Run in CameraLab after peer_check and patch_stats."""
from sklearn.linear_model import LogisticRegression
from cue_ablation import (split,coverage,table,read,subset,datasets,np,save,ROOT,fit,GROUPS,
                          StandardScaler,scores,threadpool_limits,encoder,rotate,ANGLES)


from kiss_metric import metric,pack,compare,normalize,csv
from record64 import encode
from collections import defaultdict


from patch_stats import picture,load,ThreadPoolExecutor,torch,F,Path,cv2
from look_data import groups


def support(order):
    records,cats,cache=load(True)
    names=sum(groups(),[])
    with Path('abo/pose-fold-manifest.csv').open() as f:
        jobs=list(csv.DictReader(f))[:960]
    assert [(r['spin'],int(r['degrees'])) for r in jobs]==[(names[k],a)
            for k in order[:,:40].ravel() for a in (45,135,225,315)]
    def extract(items):
        values=[]
        with ThreadPoolExecutor(4) as pool:
            for i in range(0,len(items),32):
                rgb=np.stack(list(pool.map(picture,items[i:i+32])))
                x=F.avg_pool2d(torch.from_numpy(rgb).permute(0,3,1,2).float()/255,2)
                fg=x.amin(1,keepdim=True)*255<235
                narrow=2*fg.any(2).sum(2)<fg.any(3).sum(2)
                count=(F.avg_pool2d(fg.float(),14)>=.5).flatten(1).sum(1)
                values.append(np.column_stack([count,narrow]))
        return np.vstack(values)
    original=np.column_stack([cache['count'],cache['narrow']]).astype(int)
    assert np.array_equal(original[::100],extract(records[::100]))
    ob=extract(jobs)
    for a in (original,ob):
        assert a[:,0].min()>0 and a[:,0].max()<=256
        print('support',len(a),a[:,0].min(),a[:,0].max(),flush=True)
    return original,ob


def attach(d,a):
    return dict(d,lab=np.column_stack([d['lab'],a]))


def head(train,refs,short):
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for key,width in [('low',256),('sig',128)]:
        mu=train[key].mean(0)
        model[key+'_mean']=mu
        p=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
        views=list(np.split(train[key],len(train[key])//160))+[r[key] for r in refs]
        lam,u,_=metric([normalize((v-mu).astype(float)) for v in views])
        model[key+'_proj']=(((u*np.sqrt(lam))@u.T)@p).astype('f')
    def enc(d):
        a=dict(d,lab=d['lab'][:,:16].astype('u1'))
        rec=np.frombuffer(pack(model,a,2),'u1').reshape(-1,64).copy()
        if short:
            rec[:,31]=0
        q=subset(a,slice(1,None,2))
        x=compare(model,rec.tobytes(),q)[1]
        if short:
            bits=np.unpackbits(rec[:,:31],axis=1).astype(float)*2-1
            v=normalize(normalize(q['low']-model['low_mean'])@model['low_proj'][:,:248])
            x[:,:,0]=v.astype(float)@bits.T/np.sqrt(248)
            rec[:,31]=np.minimum(255,np.rint(d['lab'][::2,16].reshape(-1,2).mean(1))).astype('u1')
        blob=rec.tobytes()
        assert len(blob)==16*len(a['lab'])
        return x,np.frombuffer(blob,'u1').reshape(-1,64)[:,31]
    x=enc(train)[0]
    scale=StandardScaler().fit(x.reshape(-1,15))
    def design(v):
        return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
    w,_=fit(design(x),'smooth',None)
    def run(d):
        x,byte=enc(d)
        a=design(x)
        z=a@w
        n=z.shape[1]
        s,mask,c,right,probe=scores(z,0)
        ids=(np.arange(n)[:,None]+np.arange(22))%n
        q=2*probe+np.arange(2*n)%2
        order=np.argsort(s,axis=2,kind='stable')
        top,second=order[:,:,-1],order[:,:,-2]
        r=np.arange(n)[:,None]
        win=ids[r,top]
        runner=ids[r,second]
        best=z[q,win]
        gap=best-z[q,runner]
        assert np.array_equal(c,np.where(gap>0,best+.5*gap,-np.inf))
        assert np.array_equal(right,(gap[:,:44]>0)&(win[:,:44]==probe[:,:44]))
        u=np.log1p(d['lab'][1::2,16].astype(float))[q]
        g=np.log1p(byte.astype(float))[win] if short else np.zeros_like(u)
        features=np.dstack([best,gap,u,g,abs(u-g),u*g])
        return features,s,mask,right,probe
    return run


def study(short,order,fam,digest,orig,obinfo,rows,strata):
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=attach(read('opposite'),orig[:2928])
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    ob=attach(subset(read('pose-fold'),slice(960)),obinfo)
    refs=[ref for i,cat,ref,d,_ in datasets() if i>=6]
    assert len(refs)==4 and all(len(v['low'])==48 for v in refs)
    with (ROOT/'fixed-coverage.csv').open() as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==8 and all(r['single']==r['n'] for r in audit)
    widths=[2,3,6] if short else [2,3]
    X,Y=[],[]
    for omit in [[0,1,2],[3],[4],[5]]:
        keep=np.setdiff1d(np.arange(6),omit)
        assert not set(fam[keep,:40].ravel())&set(fam[omit,:40].ravel())
        run=head(fetch(order[keep,:40]),refs,short)
        for i in omit:
            for angle in ANGLES:
                d=subset(ob,slice(160*i,160*i+160)) if angle%90 else fetch(order[i,:40])
                v,_,_,right,probe=run(rotate(d,angle))
                assert (np.bincount(probe.ravel())==80).all()
                X.append(v.reshape(-1,6))
                Y.append(np.pad(right,((0,0),(0,36))).ravel())
    x,y=np.vstack(X),np.concatenate(Y)
    assert len(x)==len(y)==76800
    print('training',y.sum(),len(y),'constant',np.flatnonzero(np.ptp(x,axis=0)==0),flush=True)
    scale=StandardScaler().fit(x)
    models={}
    for k in widths:
        clf=LogisticRegression(C=1,max_iter=2000,tol=1e-10)
        clf.fit(scale.transform(x)[:,:k],y,sample_weight=np.full(len(y),1/320))
        assert clf.n_iter_[0]<2000
        models[k]=clf
    def confidence(v,k):
        if k:
            c=models[k].decision_function(scale.transform(v.reshape(-1,6))[:,:k]).reshape(v.shape[:2])
        else:
            c=v[:,:,0]+.5*v[:,:,1]
        return np.where(v[:,:,1]>0,c,-np.inf)
    archive=table('peer-check')
    run=head(fetch(order[:,:40]),refs,short)
    cal=[run(fetch(ix[40:80])) for ix in order]
    p=np.concatenate([s[m] for _,s,m,*_ in cal])
    assert len(p)==411840
    hs={k:np.nextafter(max(confidence(v,k)[:,44:].max() for v,*_ in cal),np.inf) for k in widths}
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=attach(read('azimuth'),orig[4476:])
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            d=attach(d,orig[2928+ix])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    for (group,cat,angle),d in test.items():
        v,s,m,right,probe=run(d)
        narrow=d['lab'][1::2,17][2*probe+np.arange(probe.shape[1])%2]
        for limit in (823,len(p)*35//10000):
            t=np.nextafter(np.sort(p)[-1-limit],np.inf)
            assert (p>=t).sum()<=limit
            raw=v[:,:,0]>=t
            for k,h in hs.items():
                arm=('full' if not short else 'short')+str(k)
                accept=raw&(confidence(v,k)>=h)
                hit=accept[:,:44]&right
                lab=dict(arm=arm,group=group,category=cat,start=angle,limit=limit)
                for thin in [0,1]:
                    z=narrow==thin
                    strata.append(dict(**lab,thin=thin,known=z[:,:44].sum(),correct=(hit&z[:,:44]).sum(),
                           absent=z[:,44:].sum(),unknown=(accept[:,44:]&z[:,44:]).sum()))
                for scope,n in [('first',1),('all',len(v))]:
                    err=accept[:n,44:]
                    a=hit[:n]
                    counts=dict(correct=a.sum(),known=a.size,plus=a[:,::2].sum(),minus=a[:,1::2].sum(),
                        rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),
                        unknown=err.sum(),absent=err.size,ever=len(set(probe[:n,44:][err])),
                        false_pairs=(s[:n][m[:n]]>=t).sum(),pairs=m[:n].sum())
                    if not short and k==2 and limit==823:
                        ref,=[r for r in archive if r['width']=='2' and r['category']==cat and
                             r['start']==str(angle) and r['scope']==scope]
                        assert all(str(val)==ref[key] for key,val in counts.items())
                    rows.append(dict(**lab,scope=scope,t=t,h=h,eligible=(raw[:n,:44]&right[:n]).sum(),**counts))


if __name__=='__main__':
    with threadpool_limits(1):
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        order,fam,digest=split()
        orig,ob=support(order)
        rows,strata=[],[]
        for short in [False,True]:
            study(short,order,fam,digest,orig,ob,rows,strata)
        assert len(rows)==len(strata)==440
        save(ROOT/'visibility.csv',rows)
        save(ROOT/'visibility-thin.csv',strata)
