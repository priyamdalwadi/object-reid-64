"""From CameraLab after azimuth and band_grad."""
from patch_stats import (split,coverage,table,read,subset,datasets,np,save,ROOT,StandardScaler,
    scores,evaluate,threadpool_limits,rotate,ANGLES,fit,pack,cv2,Path,ThreadPoolExecutor,
    HASH,torch,F,Dinov2Model,digest,normalize,compare,picture,load)

def margin(z):
    i=np.arange(480)
    same=i[:,None]//80==np.arange(240)//40
    wrong=same&(i[:,None]//2!=np.arange(240))
    assert (wrong.sum(1)==39).all()
    return z[i,i//2]-z[wrong].reshape(480,39).max(1)


def run():
    cv2.setNumThreads(1)
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    records,cats,result=load(True)
    fields=np.arange(len(records))
    original=np.zeros_like(result['cls'])
    def attach(d,f):
        assert len(d['low'])==len(f)
        original[f]=d['low']
        return dict(d,low=f[:,None])
    old=attach(read('opposite'),fields[:2928])
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    cal=[fetch(ix[40:80]) for ix in order]
    pools={'same':train,'separate':fetch(order[:,80:120])}
    sets=[set(fam[:,i:i+40].ravel()) for i in [0,40,80]]
    assert sum(map(len,sets))==len(set.union(*sets))
    assert sum(map(len,clean.values()))==387
    print('role family counts',list(map(len,sets)),flush=True)
    test={}
    oblique=attach(read('azimuth'),fields[4476:])
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,_,d,_ in datasets():
        if i>=6:
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            d=attach(d,fields[2928+ix])
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    for key,width in [('low',256),('sig',128)]:
        model[key+'_mean']=train[key].mean(0)
        model[key+'_proj']=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
    rows,logs,margins=[],[],[]
    control={}
    tails={}
    updated=dict(read('open-block'),trained=read('last-block')['trained'])
    prior=table('open-block')
    for arm in ['base','trained','float','sign']:
        desc=original if arm=='base' else updated[arm]
        assert np.isfinite(desc).all()
        model['low_mean']=desc[train['low'].ravel()].mean(0)
        def matrix(d):
            a=dict(d,low=desc[d['low'].ravel()])
            blob=pack(model,a,2)
            assert len(blob)==16*len(a['low'])
            suffix=np.frombuffer(blob,'u1').reshape(-1,64)[:,32:].copy()
            assert np.array_equal(tails.setdefault(id(d),suffix),suffix)
            return compare(model,blob,subset(a,slice(1,None,2)))[1]
        features={name:matrix(d) for name,d in pools.items()}
        calibration=[matrix(d) for d in cal]
        panels={key:matrix(d) for key,d in test.items()}
        for role,x in features.items():
            scale=StandardScaler().fit(x.reshape(-1,15))
            def design(v):
                return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
            w,diag=fit(design(x),'smooth',None)
            raw=np.r_[w[:-1]/scale.scale_,w[-1]-scale.mean_@(w[:-1]/scale.scale_)]
            blocks=[scores(design(v)@w,0) for v in calibration]
            p=np.concatenate([s[m] for s,m,*_ in blocks])
            t=np.nextafter(np.sort(p)[-824],np.inf)
            h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
            assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
            logs.append(dict(arm=arm,role=role,t=t,h=h,**diag,
                **{'w'+str(i):val for i,val in enumerate(w)},
                **{'raw'+str(i):val for i,val in enumerate(raw)}))
            for name,v in features.items():
                z=design(v)@w
                assert np.allclose(z,v@raw[:-1]+raw[-1])
                for cue,vv in [('DINO',v[:,:,0]),('all',z)]:
                    gap=margin(vv)
                    margins.append(dict(arm=arm,role=role,pool=name,cue=cue,rank=(gap>0).sum(),
                        n=len(gap),mean=gap.mean(),p05=np.quantile(gap,.05),median=np.median(gap)))
            for key,v in panels.items():
                group,cat,angle=key
                z=design(v)@w
                s,_,c,right,_=scores(z,0)
                eligible=(s[:,:44].max(2)>=t)&right
                hit=eligible&(c[:,:44]>=h)
                err=(s[:,44:].max(2)>=t)&(c[:,44:]>=h)
                if role=='same':
                    control[key]=hit,err
                prev,bad=control[key]
                for row in evaluate(z,t,h):
                    if role=='same':
                        ref,=[r for r in prior if r['arm']==arm and r['category']==cat and
                             r['start']==str(angle) and r['scope']==row['scope']]
                        assert all(str(val)==ref[k] for k,val in row.items())
                        assert t==float(ref['t']) and h==float(ref['h'])
                    n=1 if row['scope']=='first' else len(hit)
                    assert hit[:n].sum()==row['correct'] and err[:n].sum()==row['unknown']
                    rows.append(dict(arm=arm,role=role,category=cat,start=angle,
                        eligible=eligible[:n].sum(),gained=(hit&~prev)[:n].sum(),lost=(~hit&prev)[:n].sum(),
                        added=(err&~bad)[:n].sum(),removed=(~err&bad)[:n].sum(),**row))
    assert len(rows)==256 and len(logs)==8 and len(margins)==32
    for name,data in [('separate-head',rows),('separate-fit',logs),('separate-margin',margins)]:
        save(ROOT/(name+'.csv'),data)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
