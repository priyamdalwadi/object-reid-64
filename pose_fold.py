"""Factorial evaluation of multi-orientation fitting and calibration."""
from fixed_transfer import (split,coverage,table,read,subset,datasets,NEW,np,save,ROOT,csv,
                            StandardScaler,scores,evaluate,threadpool_limits,groups,encoder)
from richer_training import prepare,fit
from opposite_extract import extract,Path,digest

ANGLES=(0,45,90,135)


def frames(order):
    with Path('abo/pose-fold-manifest.csv').open() as f:
        records=list(csv.DictReader(f))
    ids=sum(groups(),[])
    keys=[ids[k] for ix in [order[:,:40],order[:,40:80]] for k in ix.ravel()]
    assert len(records)==1920 and len(set(keys))==480
    owner={}
    for name in ['quarter-known','quarter-absent','transfer-sample','opposite','final-eligible','azimuth-images']:
        for r in table(name):
            assert owner.setdefault(r['sha256'],r['spin'])==r['spin']
    repeats=0
    for i,r in enumerate(records):
        k=keys[i//4]
        j=9+18*(i%4)
        assert k==r['spin'] and int(r['degrees'])==5*j and r['file']==f'reserve/{k}_{j:02d}.jpg'
        assert digest(Path('abo')/r['file'])==r['sha256']
        repeats+=r['sha256'] in owner
        assert owner.setdefault(r['sha256'],k)==k
    print('verified',len(records),'repeated',repeats,flush=True)
    extract(records,'pose-fold',allow_same_spin=True)
    return read('pose-fold')


def rotate(d,start):
    ix=(np.arange(4)+start//90)%4
    assert np.array_equal((ix*90+start%90)%360,(start+np.arange(4)*90)%360)
    return subset(d,(4*np.arange(len(d['lab'])//4)[:,None]+ix).ravel())


def main():
    order,fam,hash_id=split()
    assert hash_id=='bfa041fdb2ef16384d6f75b2c3a9eab5690dd102d05e9a992395fb7ca6619d03'
    clean=coverage(order,fam)
    old=read('opposite')
    def fetch(ix):
        return subset(old,(4*ix.reshape(-1,1)+np.arange(4)).ravel())
    train=fetch(order[:,:40])
    inputs=encoder(train)
    scale=StandardScaler().fit(inputs(train).reshape(-1,15))
    def design(d,start):
        x=inputs(rotate(d,start))
        return np.dstack([(x-scale.mean_)/scale.scale_,np.ones(x.shape[:2])])
    test={}
    for i,cat in enumerate(['chair0','chair1','chair2','table','sofa','lamp']):
        test['original',cat,0]=design(fetch(order[i,80:]),0)
    oblique=read('azimuth')
    manifest=[r for r in table('azimuth-images') if int(r['degrees'])%90==45]
    assert len(manifest)==len(oblique['lab'])==1548
    for i,cat,_,d,_ in datasets():
        if i<6:
            continue
        ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat])
        assert len(ix)==4*len(clean[cat])==len(d['lab'])
        for angle in ANGLES:
            test['extra',cat,angle]=design(subset(oblique,ix) if angle%90 else d,angle)
    rows=[]
    logs=[]
    baseline={}
    def run(f,c,w,cal):
        block=[scores(v@w,0) for batch in cal[:c] for v in batch]
        p=np.concatenate([s[m] for s,m,*_ in block])
        h=np.nextafter(max(z[:,44:].max() for _,_,z,_,_ in block),np.inf)
        t=np.nextafter(np.sort(p)[-1-len(p)//500],np.inf)
        assert len(p)==411840*c and (p>=t).sum()<=len(p)//500 and np.isfinite(h)
        logs.append(dict(fit=f,cal=c,t=t,h=h,pairs=(p>=t).sum(),**{'w'+str(i):v for i,v in enumerate(w)}))
        for key,v in test.items():
            group,cat,angle=key
            z=v@w
            s,_,trust,right,probe=scores(z,0)
            a=(s.max(2)>=t)&(trust>=h)
            hits=a[:,:44]&right
            agg=np.bincount(probe[:,:44][hits],minlength=len(s))
            if f==c==1:
                baseline[key]=agg
            for row in evaluate(z,t,h):
                if f==c==1:
                    if group=='extra':
                        prior,=[r for r in table('azimuth') if r['category']==cat and
                                int(r['start'])==angle and r['scope']==row['scope']]
                    else:
                        prior,=[r for r in table('fixed-transfer') if r['category']==cat and
                                r['arm']=='smooth' and r['scope']==row['scope']]
                        assert float(prior['t'])==t and float(prior['h'])==h
                    assert all(str(val)==prior[k] for k,val in row.items())
                all_shifts=row['scope']=='all'
                if all_shifts:
                    assert agg.sum()==row['correct'] and agg.max()<=44
                rows.append(dict(fit=f,cal=c,group=group,category=cat,start=angle,**row,
                     improved=(agg>baseline[key]).sum() if all_shifts else '',
                     declined=(agg<baseline[key]).sum() if all_shifts else '',
                     never=(agg==0).sum() if all_shifts else ''))
    parts=[prepare(design(train,0),40)]
    cal=[[design(fetch(ix[40:80]),0) for ix in order]]
    ref,=[r for r in table('lookalikes-fit') if r['arm']=='smooth']
    w=np.array([float(ref['w'+str(i)]) for i in range(16)])
    assert np.max(abs(fit([parts[0],parts[0]],0)[0]-w))<1e-5
    run(1,1,w,cal)
    print('control reproduced',flush=True)
    data=frames(order)
    for angle in ANGLES[1:]:
        ob=angle%90==45
        parts.append(prepare(design(subset(data,slice(960)) if ob else train,angle),40))
        cal.append([design(subset(data,slice(960+160*i,1120+160*i)) if ob
                           else fetch(order[i,40:80]),angle) for i in range(6)])
    rest=tuple(np.concatenate(v) for v in zip(*parts[1:]))
    w4,diag=fit([parts[0],rest],.75)
    print(diag,flush=True)
    run(1,4,w,cal)
    run(4,1,w4,cal)
    run(4,4,w4,cal)
    assert len(rows)==176
    save(ROOT/'pose-fold.csv',rows)
    save(ROOT/'pose-fold-fit.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
