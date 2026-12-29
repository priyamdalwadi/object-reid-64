"""Retrospective single-model transfer, no per-category calibration."""
from collections import Counter
from panel_tilt import scores,panel_fit,np,StandardScaler,save,ROOT,threadpool_limits,BASE,csv
from look_data import groups,audit_source,split,encoder,read,subset
from rotation import datasets,NEW


def table(name):
    with (BASE/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def coverage(order,fam):
    extra=table('final-eligible')
    old=sum(groups(),[])
    ids=old+[r['spin'] for r in extra[::4]]
    assert len(set(ids))==len(ids) and len(ids)==732+387+48
    for j in range(0,len(extra),4):
        block=extra[j:j+4]
        assert len({(r['spin'],r['category'],r['role']) for r in block})==1
        assert [int(r['degrees']) for r in block]==[0,90,180,270]
    f=audit_source(ids,extra)
    assert np.array_equal(np.array(f)[order],fam)
    total=Counter(f)
    by_id=dict(zip(ids,f))
    prior=[set(v.ravel()) for v in np.split(fam,[40,80],axis=1)]
    ref={by_id[r['spin']] for r in extra if r['role']=='ref'}
    clean={}
    logs=[]
    for cat,n in NEW.items():
        for role in ['eval','ref']:
            a=[by_id[r['spin']] for r in extra[::4] if r['category']==cat and
               (r['role']=='ref')==(role=='ref')]
            assert len(a)==(12 if role=='ref' else 22+n)
            single=[j for j,k in enumerate(a) if total[k]==1]
            if role=='eval':
                clean[cat]=np.array(single,dtype=int)
            logs.append(dict(category=cat,role=role,n=len(a),families=len(set(a)),
                        train=sum(k in prior[0] for k in a),cal=sum(k in prior[1] for k in a),
                        original=sum(k in prior[2] for k in a),ref=sum(k in ref for k in a),
                        single=len(single)))
    save(ROOT/'fixed-coverage.csv',logs)
    return clean


def evaluate(z,t,h):
    s,m,c,right,probe=scores(z,0)
    accept=(s.max(2)>=t)&(c>=h)
    n=z.shape[1]
    for scope,num in [('first',1),('all',n)]:
        hits=accept[:num,:44]&right[:num]
        err=accept[:num,44:]
        assert err.size==2*num*(n-22) and m[:num].sum()==44*(n-1)*num
        yield dict(scope=scope,n=n,correct=hits.sum(),known=hits.size,
                   plus=hits[:,::2].sum(),minus=hits[:,1::2].sum(),rank=right[:num].sum(),
                   wrong=(accept[:num,:44]&~right[:num]).sum(),unknown=err.sum(),absent=err.size,
                   ever=len(set(probe[:num,44:][err])),false_pairs=(s[:num][m[:num]]>=t).sum(),
                   pairs=m[:num].sum())


def main(observer=None):
    order,fam,digest=split()
    assert digest=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    inputs=encoder(train)
    x=inputs(train)
    scale=StandardScaler().fit(x.reshape(-1,15))
    def design(v):
        return np.dstack([(v-scale.mean_)/scale.scale_,np.ones(v.shape[:2])])
    cal=[design(inputs(fetch(ix[40:80]))) for ix in order]
    test=[design(inputs(fetch(ix[80:]))) for ix in order]
    models={}
    for arm in (['smooth'] if observer else ['smooth','within','tilt_smooth']):
        w,_=panel_fit(design(x),arm,np.arange(6))
        if arm!='tilt_smooth':
            ref,=[r for r in table('lookalikes-fit') if r['arm']==arm]
            assert np.array_equal(w,[float(ref['w'+str(i)]) for i in range(16)])
            for i,v in enumerate(test):
                for row in evaluate(v@w,float(ref['t']),float(ref['h'])):
                    prev,=[r for r in table('lookalikes') if r['arm']==arm and
                           int(r['panel'])==i and r['scope']==row['scope']]
                    assert all(str(row[k])==prev[k] for k in row.keys()&prev.keys())
        group=[scores(v@w,0) for v in cal]
        p=np.concatenate([s[m] for s,m,*_ in group])
        h=np.nextafter(max(c[:,44:].max() for _,_,c,_,_ in group),np.inf)
        t=np.nextafter(np.sort(p)[-824],np.inf)
        assert len(p)==411840 and (p>=t).sum()<=823 and np.isfinite(h)
        models[arm]=(w,t,h)
    rows=[]
    def run(name,cat,v):
        for arm,(w,t,h) in models.items():
            if observer:
                if name!='single':
                    observer(cat,v@w,t,h)
                continue
            for row in evaluate(v@w,t,h):
                rows.append(dict(group=name,category=cat,arm=arm,t=t,h=h,**row))
    for i,v in enumerate(test):
        run('original',['chair0','chair1','chair2','table','sofa','lamp'][i],v)
    for i,cat,_,data,_ in datasets():
        if i<6:
            continue
        assert cat==list(NEW)[i-6] and len(data['lab'])==4*(22+NEW[cat])
        v=design(inputs(data))
        run('extra',cat,v)
        idx=clean[cat]
        if len(idx)>=23:
            run('single',cat,v[(2*idx[:,None]+np.arange(2)).ravel()][:,idx])
    if not observer:
        save(ROOT/'fixed-transfer.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
