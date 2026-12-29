"""Run from CameraLab after hetero."""
from hetero import (match,summarize,hashlib,split,coverage,table,read,subset,datasets,np,save,
    ROOT,moments,StandardScaler,scores,threadpool_limits,rotate,ANGLES,fit,normalize,csv,metric)


def combine(z,u):
    s,m,c,right,probe=scores(z,0)
    other=scores(u,0)[0]
    winner=s.argmax(2)
    excluded=np.arange(22)==winner[:,:,None]
    orig=s.max(2)
    gap=orig-np.where(excluded,-np.inf,s).max(2)
    second=np.take_along_axis(other,winner[:,:,None],2)[:,:,0]
    lead=second-np.where(excluded,-np.inf,other).max(2)
    assert np.array_equal(c,np.where(gap>0,orig+.5*gap,-np.inf))
    assert np.array_equal(lead<0,second<other.max(2))
    scaled=second+.5*lead
    choices=dict(replace=c,scaled=scaled,mean=(c+scaled)/2,
                 scaled_score=second+.5*gap,scaled_gap=orig+.5*lead)
    out={k:(s,m,np.where(gap>0,v,-np.inf),right,probe) for k,v in choices.items()}
    return out,(orig,second,gap,lead)


def prepare(attach=lambda d,i:d,reference_output=None,ref_map=None,omit=None):
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=attach(read('opposite'),np.arange(2928))
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    refs=[]
    cal=[fetch(ix[40:80]) for ix in order]
    halves=[{},{}]
    oblique=attach(read('azimuth'),np.arange(4476,6024))
    records=table('azimuth-images')
    manifest=[r for r in records if int(r['degrees'])%90==45]
    ids=[set(),set()]
    for i,cat,ref,d,_ in datasets():
        if i<6:
            continue
        if cat!=omit:
            refs.append(ref if ref_map is None else ref_map(ref,cat))
        ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
        d=attach(d,2928+ix)
        names=[manifest[j]['spin'] for j in ix[::4]]
        assert names==[r['spin'] for r in records if r['category']==cat and r['degrees']=='0']
        assert len(names)==len(clean[cat])==len(set(names))
        parts=np.array_split(sorted(range(len(names)),key=lambda j:
            hashlib.sha256(('domain-v1/'+names[j]).encode()).digest()),2)
        for fold,take in enumerate(parts):
            ids[fold].update(names[j] for j in take)
            for angle in ANGLES:
                view=rotate(subset(oblique,ix) if angle%90 else d,angle)
                halves[fold][cat,angle]=subset(view,(4*take[:,None]+np.arange(4)).ravel())
    assert not ids[0]&ids[1] and len(ids[0]|ids[1])==387
    with (ROOT/'fixed-coverage.csv').open() as f:
        audit=list(csv.DictReader(f))
    assert len(audit)==8 and all(r['single']==r['n'] for r in audit)
    assert (omit is None or omit in clean) and len(refs)==4-int(omit is not None) and all(len(v['low'])==48 for v in refs)
    if reference_output is not None:
        reference_output.extend(refs)
    model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
    logs=[]
    transforms={}
    for key,width in [('low',256),('sig',128)]:
        mu=train[key].mean(0)
        model[key+'_mean']=mu
        p=np.random.default_rng(2026).normal(size=(len(mu),width)).astype('f')
        def pool(views):
            return np.average([moments(normalize((v-mu).astype(float))) for v in views],
                              axis=0,weights=list(map(len,views)))
        source=pool(list(np.split(train[key],6))+[r[key] for r in refs])
        for fold in range(2):
            views=[d[key] for (cat,_),d in halves[1-fold].items() if cat!=omit]
            n=len(ids[1-fold])-(len(halves[1-fold][omit,0][key])//4 if omit else 0)
            assert sum(map(len,views))==16*n
            target=pool(views)
            for arm,c in [('blend',(source+target)/2)]:
                lam,u,ridge=metric(*c)
                transforms[fold,arm,key]=(((u*np.sqrt(lam))@u.T)@p).astype('f')
                logs.append(dict(fold=fold,arm=arm,key=key,extra=0 if arm=='full' else n,
                    ridge=ridge,rank=(lam>1e-8).sum(),effective=lam.sum()**2/(lam@lam)))
    return model,transforms,train,cal,halves


def run(observer=None):
    model,transforms,train,cal,halves=prepare()
    rows,budget=[],[]
    prior=[r for r in table('segment') if r['arm']=='replace']
    stats,control={},{}
    strata=[]
    margins=[]
    for fold in range(2):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,'blend',key]
        fitted=match(model,train,None,stats)
        calx=[match(model,d,None,stats) for d in cal]
        panels={k:match(model,d,(fold,*k),stats) for k,d in halves[fold].items()}
        def train_head(arm):
            x=fitted[arm]
            scale=StandardScaler().fit(x.reshape(-1,15))
            def design(v):
                return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
            w,_=fit(design(x),'smooth',None)
            return lambda batch: design(batch[arm])@w
        primary=train_head('replace')
        secondary=train_head('scaled')
        def pair(v):
            return combine(primary(v),secondary(v))
        blocks=[pair(v)[0] for v in calx]
        p=np.concatenate([b['replace'][0][b['replace'][1]] for b in blocks])
        t=np.nextafter(np.sort(p)[-824],np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823
        tests={}
        for key,v in panels.items():
            tests[key],data=pair(v)
            for role,sl in [('known',slice(0,44)),('unknown',slice(44,None))]:
                a,b,g,l=[y[:,sl] for y in data]
                margins.append(dict(fold=fold,category=key[0],start=key[1],role=role,n=l.size,
                    reversed=(l<0).sum(),ties=(l==0).sum(),original_sd=a.std(),scaled_sd=b.std(),
                    gap=g.mean(),lead=l.mean()))
        for arm in blocks[0]:
            h=np.nextafter(max(b[arm][2][:,44:].max() for b in blocks),np.inf)
            assert np.isfinite(h)
            good,bad=[],[]
            for (cat,angle),result in tests.items():
                s,m,c,right,probe=result[arm]
                assert all(result[arm][k] is result['replace'][k] for k in (0,1,3,4))
                strata.extend(summarize((fold,cat,angle),arm,stats,control,result[arm],t,h))
                if observer is not None and arm=='scaled_score':
                    observer(fold,cat,angle,result[arm],stats[fold,cat,angle],t,h)
                valid=np.where(s.max(2)>=t,c,-np.inf)
                good.extend(valid[:,:44][right])
                bad.extend(valid[:,44:].ravel())
                accept=valid>=h
                for scope,n in [('first',1),('all',len(s))]:
                    hits=accept[:n,:44]&right[:n]
                    err=accept[:n,44:]
                    row=dict(eligible=((s[:n,:44].max(2)>=t)&right[:n]).sum(),n=len(s),
                        correct=hits.sum(),known=hits.size,plus=hits[:,::2].sum(),minus=hits[:,1::2].sum(),
                        rank=right[:n].sum(),wrong=(accept[:n,:44]&~right[:n]).sum(),unknown=err.sum(),
                        absent=err.size,ever=len(set(probe[:n,44:][err])),false_pairs=(s[:n][m[:n]]>=t).sum(),
                        pairs=m[:n].sum())
                    r,=[r for r in prior if r['fold']==str(fold) and r['category']==cat
                        and r['start']==str(angle) and r['scope']==scope]
                    assert t==float(r['t']) and all(str(row[k])==r[k] for k in
                            ['rank','eligible','false_pairs','pairs','known','absent'])
                    if arm=='replace':
                        assert h==float(r['h']) and all(str(v)==r[k] for k,v in row.items())
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,scope=scope,t=t,h=h,**row))
            cut=np.sort(bad)[-1-(len(bad)-1)//100]
            assert (np.array(bad)>cut).sum()*100<len(bad)
            budget.append(dict(fold=fold,arm=arm,correct=(np.array(good)>cut).sum(),
                          known=sum(r['known'] for r in rows if r['fold']==fold and r['arm']==arm
                                    and r['scope']=='all'),unknown=(np.array(bad)>cut).sum(),absent=len(bad)))
    assert len(rows)==320 and len(strata)==960 and len(margins)==64
    save(ROOT/'dual-gate.csv',rows)
    save(ROOT/'dual-gate-strata.csv',strata)
    save(ROOT/'dual-gate-budget.csv',budget)
    save(ROOT/'dual-gate-margins.csv',margins)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
