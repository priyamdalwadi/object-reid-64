"""CameraLab after mutual_extract and dual_gate."""
from dual_gate import (combine,match,hashlib,split,coverage,table,read,subset,datasets,np,save,
    ROOT,moments,StandardScaler,threadpool_limits,rotate,ANGLES,fit,normalize,csv,metric)
from unicom_extract import records as images
from segment import pack,encode
from selective import head


def run():
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    items=images()
    with np.load(ROOT/'mutual.npz') as c:
        assert np.array_equal(c['sha'],[r['sha256'] for r in items])
        cache={k:c[k] for k in ['cls','mean6','mean12','weighted6','weighted12']}
    def join(d,i):
        assert (cache['cls'][i]*d['low']).sum(1).min()>.9999
        return dict(d,lab=np.column_stack([d['lab'].astype(int),i]))
    old=join(read('opposite'),np.arange(2928))
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    refs=[]
    cal=[fetch(ix[40:80]) for ix in order]
    halves=[{},{}]
    oblique=join(read('azimuth'),np.arange(4476,6024))
    records=table('azimuth-images')
    manifest=[r for r in records if int(r['degrees'])%90==45]
    ids=[set(),set()]
    for i,cat,ref,d,_ in datasets():
        if i<6:
            continue
        rid=np.array([i for i in range(6024,6216) if items[i]['category']==cat])
        refs.append(join(ref,rid))
        ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
        d=join(d,2928+ix)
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
    assert len(refs)==4 and all(len(v['low'])==48 for v in refs)
    prior=[r for r in table('dual-gate') if r['arm']=='scaled_score']
    suffix={}
    rows,budget=[],[]
    for arm in cache:
        def inputs(d):
            ix=d['lab'][:,16]
            assert np.array_equal(ix[::4]^2,ix[2::4])
            if arm=='cls':
                z=d['low']
            else:
                query=cache[arm.replace('weighted','mean')]
                z=query[ix].copy()
                z[::2]=cache[arm][ix[::2]]
                assert np.array_equal(z[1::2],query[ix[1::2]])
            return dict(d,low=z,lab=d['lab'][:,:16].astype('u1'))
        training=inputs(train)
        calibration=list(map(inputs,cal))
        panels=[{k:inputs(v) for k,v in f.items()} for f in halves]
        reference=list(map(inputs,refs))
        model=dict(mean=np.zeros(15),scale=np.ones(15),weights=np.zeros(15),offset=0.)
        for fold in range(2):
            for key,width in [('low',256),('sig',128)]:
                mu=training[key].mean(0)
                model[key+'_mean']=mu
                p=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
                def pool(views):
                    return np.average([moments(normalize((v-mu).astype(float))) for v in views],
                                      axis=0,weights=list(map(len,views)))
                source=pool(list(np.split(training[key],6))+[r[key] for r in reference])
                target=pool([d[key] for d in panels[1-fold].values()])
                lam,u,_=metric(*((source+target)/2))
                model[key+'_proj']=(((u*np.sqrt(lam))@u.T)@p).astype('f')
            def features(v,label):
                g=np.frombuffer(pack(model,v,2),'u1').reshape(-1,64).copy()
                g[:,24:32]=encode(v['lab'])[0]
                tail=g[:,24:].copy()
                assert np.array_equal(suffix.setdefault((fold,label),tail),tail)
                return match(model,v,None,{})
            x=features(training,'train')
            primary=head(x['replace'])
            secondary=head(x['scaled'])
            def score(v,label):
                batch=features(v,label)
                return combine(primary(batch['replace']),secondary(batch['scaled']))[0]['scaled_score']
            blocks=[score(v,i) for i,v in enumerate(calibration)]
            p=np.concatenate([s[m] for s,m,*_ in blocks])
            t=np.nextafter(np.sort(p)[-824],np.inf)
            h=np.nextafter(max(b[2][:,44:].max() for b in blocks),np.inf)
            assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
            good,bad=[],[]
            for (cat,angle),v in panels[fold].items():
                s,m,c,right,probe=score(v,(cat,angle))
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
                    if arm=='cls':
                        ref,=[r for r in prior if r['fold']==str(fold) and r['category']==cat
                            and r['start']==str(angle) and r['scope']==scope]
                        assert t==float(ref['t']) and h==float(ref['h'])
                        assert all(str(v)==ref[k] for k,v in row.items())
                    rows.append(dict(fold=fold,arm=arm,category=cat,start=angle,scope=scope,t=t,h=h,**row))
            cut=np.sort(bad)[-1-(len(bad)-1)//100]
            assert (np.array(bad)>cut).sum()*100<len(bad)
            budget.append(dict(fold=fold,arm=arm,correct=(np.array(good)>cut).sum(),
                          known=sum(r['known'] for r in rows if r['fold']==fold and r['arm']==arm
                                    and r['scope']=='all'),unknown=(np.array(bad)>cut).sum(),absent=len(bad)))
    assert len(rows)==320 and len(budget)==10
    save(ROOT/'mutual.csv',rows)
    save(ROOT/'mutual-budget.csv',budget)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
