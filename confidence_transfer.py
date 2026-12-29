"""Frozen held-out evaluation. Run from CameraLab after manifest freeze."""
from confidence_floor import (np,BASE,ROOT,csv,save,threadpool_limits,frozen,measurements)
from winner_trust import build,read,features,StandardScaler,subset
from opposite_extract import extract
from confidence_pool import CATEGORIES


def count(group,f,t,h,n):
    block,d,y,ids=group
    z=d[:,:,0]
    accept=(z>=t)&(d[:,:,1]>0)&(f(d)>=h)
    known=accept[:n,:44]
    hit=known&y[:n,:44]
    err=accept[:n,44:]
    pairs=measurements([b[:2] for b in block[:n]])[2]
    assert len(pairs)==(44*len(block)-44)*n
    return dict(correct=hit.sum(),rank=y[:n].sum(),known=hit.size,
                plus=hit[:,::2].sum(),minus=hit[:,1::2].sum(),
                wrong=(known&~hit).sum(),unknown=err.sum(),absent=err.size,
                ever=len(set(ids[:n,44:][err])),pairs=len(pairs),false_pairs=(pairs>=t).sum(),
                raw_reject=(y[:n]&(z[:n]<t)).sum(),
                confidence_reject=(y[:n]&(z[:n]>=t)&~accept[:n]).sum())


def verify(x,scale,w,f,t,h,group):
    raw=np.dstack([(x-scale.mean_)/scale.scale_,np.ones(x.shape[:2])])@w
    n=len(group[0])
    for j in range(n):
        gallery=(j+np.arange(22))%n
        order=(2*j+np.arange(2*n))%(2*n)
        a=raw[:,gallery]
        idx=np.argsort(a,kind='stable')
        top=idx[:,-1]
        second=idx[:,-2]
        best=a[np.arange(2*n),top]
        gap=best-a[np.arange(2*n),second]
        other=a[np.arange(2*n)[:,None],idx[:,:-1]]
        feat=x[:,gallery]
        lead=feat[np.arange(2*n),top]
        mean=feat[np.arange(2*n)[:,None],idx[:,:-1]].mean(1)
        runner=feat[np.arange(2*n),second]
        design=np.column_stack([best,gap,other.mean(1),other.std(1),lead,lead-runner,lead-mean])
        assert np.allclose(group[1][j],design[order],rtol=0,atol=1e-12)
        assert np.array_equal(group[2][j],((gallery[top]==np.arange(2*n)//2)&(gap>0))[order])
        assert np.array_equal((f(design[None])[0]>=h)[order],f(group[1][j:j+1])[0]>=h)
        mask=gallery!=np.arange(2*n)[:,None]//2
        assert ((a>=t)&mask).sum()==(measurements([group[0][j][:2]])[2]>=t).sum()


def main():
    models,gates,floors,test=frozen()
    f,t,h=models['blend'],floors[823],gates['blend']
    assert (t,h)==(.6496707008863069,1.0080811311588265)
    prior=[r for r in csv.DictReader((BASE/'confidence-floor.csv').open())
           if r['arm']=='blend' and r['limit']=='823']
    assert len(prior)==12
    for r in prior:
        result=count(test[int(r['panel'])],f,t,h,1 if r['scope']=='first' else 42)
        assert all(int(r[k])==result[k] for k in result if k in r)
    print('Exact development parity',flush=True)
    train,_,_,_,encode=features(True)
    scale=StandardScaler().fit(train.reshape(-1,15))
    model,=[r for r in csv.DictReader((BASE/'lookalikes-fit.csv').open()) if r['arm']=='within']
    w=np.array([float(model['w'+str(i)]) for i in range(16)])
    manifest=list(csv.DictReader((BASE/'confidence-manifest.csv').open()))
    assert len(set(r['spin'] for r in manifest))*4==len(manifest)
    for j in range(0,len(manifest),4):
        batch=manifest[j:j+4]
        assert len({(r['category'],r['spin']) for r in batch})==1
        assert [int(r['degrees']) for r in batch]==[0,90,180,270]
    assert set(r['category'] for r in manifest)<=set(CATEGORIES)
    by_hash={}
    for r in manifest:
        assert by_hash.setdefault(r['sha256'],r['spin'])==r['spin']
    print('Within-spin repeated files',len(manifest)-len(by_hash),flush=True)
    counts={c:sum(v['category']==c for v in manifest)//4 for c in CATEGORIES}
    assert max(counts.values())<=32
    active=[c for c in CATEGORIES if counts[c]>=23]
    manifest=[r for r in manifest if r['category'] in active]
    extract(manifest,'confidence-transfer',allow_same_spin=True)
    data=read('confidence-transfer')
    rows=[]
    encoded={}
    for cat in CATEGORIES:
        ix=np.array([j for j,r in enumerate(manifest) if r['category']==cat],dtype=int)
        n=len(ix)//4
        assert n<=32
        if n<23:
            print('Unevaluable',cat,counts[cat])
            continue
        encoded[cat]=encode(subset(data,ix))
    for cat,x in encoded.items():
        n=x.shape[1]
        group=build(x,scale,w,True)
        verify(x,scale,w,f,t,h,group)
        for scope,k in [('first',1),('all',n)]:
            rows.append(dict(category=cat,scope=scope,ids=n,**count(group,f,t,h,k)))
    for scope in ['first','all']:
        pooled={k:sum(r[k] for r in rows if r['scope']==scope) for k in rows[0] if k not in ('category','scope')}
        print(scope,pooled)
        rows.append(dict(category='pooled',scope=scope,**pooled))
    save(ROOT/'confidence-transfer.csv',rows)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
