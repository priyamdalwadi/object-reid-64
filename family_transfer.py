"""Fixed within-category head on four new-family ABO galleries."""
from lookalikes import features,np,StandardScaler,trials,audit,outcomes,save,ROOT,threadpool_limits
from look_data import BASE,csv,subset,read
from family_pool import CATS
from opposite_extract import extract


def rows(file):
    with (BASE/file).open() as f:
        return list(csv.DictReader(f))


def independent(s,t,h,n):
    count=np.zeros(4,int)
    for start in range(n):
        gallery=(start+np.arange(22))%42
        z=s[:,gallery]
        truth=np.arange(84)//2
        enrolled=np.isin(truth,gallery)
        leader=gallery[z.argmax(1)]
        order=np.sort(z,axis=1)
        top=order[:,-1]
        gap=top-order[:,-2]
        accept=(gap>0)&(top>=t)&(top+.5*gap>=h)
        count+=np.array([(accept&(leader==truth)).sum(),(accept&~enrolled).sum(),
                         ((z>=t)&(gallery!=truth[:,None])).sum(),
                         (accept&enrolled&(leader!=truth)).sum()])
    return count


def main():
    train,_,test,_,inputs=features(True)
    standard=StandardScaler().fit(train.reshape(-1,15))
    model,=[r for r in rows('lookalikes-fit.csv') if r['arm']=='within']
    w=np.array([float(model['w'+str(i)]) for i in range(16)])
    t=float(model['t'])
    h=7.245785385190307
    assert t==-0.030197592284153526
    def score(x):
        return np.dstack([(x-standard.mean_)/standard.scale_,np.ones(x.shape[:2])])@w
    prior=[d for d in rows('identity-gate.csv') if d['arm']=='within' and d['budget']=='1']
    assert len(prior)==12
    for r in prior:
        assert h==float(r['threshold'])
        n=1 if r['scope']=='first' else 42
        d=audit(trials(score(test[int(r['panel'])]),n),'sum',t,h)
        assert all(int(r[k])==v for k,v in d.items())
    print('Frozen development parity confirmed',flush=True)
    manifest=rows('family-manifest.csv')
    assert len(manifest)==672 and len(set(r['spin'] for r in manifest))==168
    for j in range(0,672,4):
        batch=manifest[j:j+4]
        assert all(r['spin']==batch[0]['spin'] and r['category']==CATS[j//168] for r in batch)
        assert [int(r['degrees']) for r in batch]==[0,90,180,270]
    extract(manifest,'family-transfer')
    data=read('family-transfer')
    logs=[]
    for i,cat in enumerate(CATS):
        x=inputs(subset(data,slice(168*i,168*(i+1))))
        s=score(x)
        block=trials(s,42)
        _,err,info=outcomes(block,t,h)
        for scope,n in [('first',1),('all',42)]:
            d=audit(block[:n],'sum',t,h)
            assert np.array_equal(independent(s,t,h,n),[d[k] for k in ['correct','unknown','false_pairs','wrong']])
            shift,idx=np.nonzero(err[:n])
            source=(shift+22+idx//2)%42
            target=(shift+info[1][shift,44+idx,-1])%42
            assert len(set(source))==d['ever']
            logs.append(dict(category=cat,scope=scope,ordered=len(set(zip(source,target))),**d))
    for scope in ['first','all']:
        total={k:sum(d[k] for d in logs if d['scope']==scope) for k in logs[0] if k not in ('scope','category')}
        logs.append(dict(category='pooled',scope=scope,**total))
        print(scope,total)
    save(ROOT/'family-transfer.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        main()
