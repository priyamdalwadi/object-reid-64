"""Run after unicom_extract and kiss_metric."""
from unicom_extract import records
from mask_energy import diagnostic
from collections import defaultdict
from kiss_metric import (split,coverage,table,read,subset,datasets,np,save,ROOT,moments,
    StandardScaler,scores,evaluate,threadpool_limits,rotate,ANGLES,fit,compare,normalize,pack,csv)


def run():
    manifest_all=records()
    with np.load(ROOT/'unicom.npz') as cache:
        assert np.array_equal(cache['sha'],[r['sha256'] for r in manifest_all])
        vec=cache['vectors']
    assert vec.shape==(6216,512) and np.allclose(np.linalg.norm(vec,axis=1),1)
    def join(d,ix):
        return dict(d,low=np.hstack([d['low'],vec[ix]]))
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=join(read('opposite'),slice(2928))
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    refs=[]
    cal=[fetch(ix[40:80]) for ix in order]
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=fetch(order[i,80:])
    oblique=join(read('azimuth'),slice(4476,6024))
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    for i,cat,ref,d,_ in datasets():
        if i>=6:
            rid=np.array([j for j in range(6024,6216) if manifest_all[j]['category']==cat])
            refs.append(join(ref,rid))
            ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
            assert len(ix)==4*len(clean[cat])==len(d['lab'])
            assert [manifest_all[j+2928]['spin'] for j in ix]==[manifest[j]['spin'] for j in ix]
            d=join(d,2928+ix)
            for angle in ANGLES:
                test['extra',cat,angle]=rotate(subset(oblique,ix) if angle%90 else d,angle)
    with (ROOT/'fixed-coverage.csv').open() as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==8 and all(r['single']==r['n'] for r in audit)
    assert len(refs)==4 and all(len(v['low'])==48 for v in refs)
    prior=[r for r in table('kiss-metric') if r['arm']=='assisted_full']
    rows,diag=[],[]
    saved={}
    for arm in ['control','replace_dino','replace_sig','fusion']:
        def inputs(d):
            low=np.ascontiguousarray(d['low'][:,:768])
            unicom=np.ascontiguousarray(d['low'][:,768:])
            sig=d['sig']
            if arm=='replace_dino':
                low=unicom
            if arm=='replace_sig':
                sig=unicom
            if arm=='fusion':
                assert np.allclose(np.linalg.norm(low,axis=1),1)
                low=np.hstack([low,unicom])/np.float32(np.sqrt(2))
            return dict(d,low=low,sig=sig)
        model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
        for key,width in [('low',256),('sig',128)]:
            raw=inputs(train)[key]
            mu=raw.mean(0)
            size=len(mu)
            model[key+'_mean']=mu
            p=np.random.default_rng(2026).normal(size=(size,width)).astype('f')
            blocks=list(np.split(raw,6))+[inputs(r)[key] for r in refs]
            views=[normalize((v-mu).astype(float)) for v in blocks]
            a,b=np.average([moments(v) for v in views],axis=0,weights=list(map(len,views)))
            ridge=np.eye(size)*(np.trace(a+b)/(2*size))
            m=np.linalg.inv(a+ridge)-np.linalg.inv(b+ridge)
            eig,u=np.linalg.eigh((m+m.T)/2)
            lam=np.maximum(eig,0)
            lam/=lam.mean()
            assert np.isclose(lam.sum(),size)
            model[key+'_proj']=(((u*np.sqrt(lam))@u.T)@p).astype('f')
        def matrix(d):
            data=inputs(d)
            blob=pack(model,data,2)
            assert len(blob)==16*len(data['lab'])
            buf=np.frombuffer(blob,'u1').reshape(-1,64)
            control=saved.setdefault(id(d),buf)
            fixed=slice(32,None) if arm!='replace_sig' else np.r_[0:32,48:64]
            assert np.array_equal(buf[:,fixed],control[:,fixed])
            return compare(model,blob,subset(data,slice(1,None,2)))[1]
        x=matrix(train)
        calibration=list(map(matrix,cal))
        panels={key:matrix(v) for key,v in test.items()}
        audit=defaultdict(list)
        scale=StandardScaler().fit(x.reshape(-1,x.shape[-1]))
        def design(v):
            return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
        w,_=fit(design(x),'smooth',None)
        blocks=[scores(design(v)@w,0) for v in calibration]
        p=np.concatenate([s[m] for s,m,*_ in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in blocks),np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        for (group,cat,angle),v in panels.items():
            mat=design(v)
            z=mat@w
            for row in evaluate(z,t,h):
                if arm=='control':
                    ref,=[r for r in prior if r['category']==cat and r['start']==str(angle)
                          and r['scope']==row['scope']]
                    assert all(str(val)==ref[k] for k,val in row.items())
                    assert t==float(ref['t']) and h==float(ref['h'])
                rows.append(dict(arm=arm,group=group,category=cat,start=angle,t=t,h=h,**row))
            audit[group].append(scores(z,0))
        for group,items in audit.items():
            diag.append(diagnostic(arm,group,items))
        print(arm,t,h,flush=True)
    assert len(rows)==176
    save(ROOT/'unicom.csv',rows)
    save(ROOT/'unicom-budget.csv',diag)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
