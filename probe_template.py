"""From CameraLab after probe_gallery."""
from probe_gallery import enrich,samples,regression,gs,np,table,ROOT,save,threadpool_limits
from segment import decode
from dual_gate import combine


def query(group):
    x=np.vstack([v[1] for v in group])
    y=np.vstack([v[2]['cyclic'] for v in group])
    mu=x.mean(0)
    scale=np.ones(len(mu))
    scale[0]=x[:,0].std() or 1.
    z=(x-mu)/scale
    w=np.linalg.solve(z.T@z+.1*len(x)/252*np.eye(len(mu)),z.T@(y-y.mean(0)))
    return lambda a:((a-mu)/scale)@w


def features(blob):
    buf=np.frombuffer(blob,'u1').reshape(-1,64)
    bits=np.unpackbits(np.hstack([buf[:,:24],buf[:,32:48]]),axis=1)
    lab=buf[:,48:].reshape(-1,4,4)
    delta=abs(decode(buf[:,24:32])).reshape(-1,4,4)
    valid=lab[:,:,:1]>0
    assert valid.any(1).all()
    summary=(np.concatenate([lab,delta],axis=2)*valid).sum(1)/valid.sum(1)
    return np.hstack([(2.*bits-1)/np.sqrt(320),summary])


def targets(group,predict):
    inputs,labels=[],[]
    for _,x,y in group:
        scores=np.stack([y['raw'],y['secondary']],axis=2)-predict(x)[:,None,:]
        j=np.arange(len(x)//2)
        i=np.arange(len(x))
        genuine=scores[i,i//2].reshape(-1,2,2).mean(1)
        other=i[:,None]//2!=j
        strongest=np.where(other,scores[:,:,0],-np.inf).argmax(0)
        assert np.all(strongest//2!=j)
        labels.append(.5*(genuine+scores[strongest,j]))
        inputs.append(features(y['blob']))
    return np.vstack(inputs),np.vstack(labels)


def train(source,target):
    a,b=targets(source,query(target))
    c,d=targets(target,query(source))
    assert len(a)==252 and len(c) in (768,780)
    w=np.r_[np.full(len(a),126/len(a)),np.full(len(c),126/len(c))]
    x,y=np.vstack([a,c]),np.vstack([b,d])
    mu=np.average(x[:,320:],axis=0,weights=w)
    sd=np.sqrt(np.average((x[:,320:]-mu)**2,axis=0,weights=w))
    sd[sd<1e-12]=1
    def design(v):
        return np.hstack([v[:,:320],np.tanh((v[:,320:]-mu)/sd)/np.sqrt(8)])
    m=np.average(design(x),axis=0,weights=w)
    z=design(x)-m
    coef=np.linalg.solve((z.T*w)@z+.1*np.eye(z.shape[1]),(z.T*w)@(y-np.average(y,axis=0,weights=w)))
    return lambda blob:(design(features(blob))-m)@coef


def run():
    gs.rows,gs.audit=[],[]
    logs=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True):
        def select(g):
            return [(b,x,y['cyclic']) for b,x,y in g]
        maps,mu,_=regression(select(source),select(target),.1,True)
        predict=train(source,target)
        configs=dict(cyclic=(0,0),half=(.5,.5),full=(1,1),secondary=(0,.5))
        for arm,factors in configs.items():
            def adjust(v):
                (orig,_,_,_,_),x,y=v
                offset=predict(y['blob'])*factors
                assert np.allclose(offset[:1],predict(y['blob'][:64])*factors)
                z=y['raw']-offset[:,0]
                u=y['secondary']-offset[:,1]
                s,m,c,right,probe=combine(z,u)[0]['scaled_score']
                if factors[0]==0:
                    assert np.array_equal(s,orig)
                idx=2*probe+np.arange(len(x))%2
                shift=(x-mu)@maps['both']
                return s-shift[idx,0,None],m,c-shift[idx,1],right,probe
            tests={k:adjust(v) for k,v in panels.items()}
            gs.observe(fold,arm,list(map(adjust,cal)),tests)
            gate=gs.audit[-2]
            for k,(s,m,c,right,probe) in tests.items():
                orig=panels[k][0][0]
                rank=s.argmax(2)
                leaders=(np.arange(len(s))[:,None]+rank)%len(s)
                fail=((s.max(2)>=gate['t'])&(c>=gate['h']))[:,44:]
                counts=np.bincount(leaders[:,44:][fail],minlength=len(s))
                logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],n=len(s),
                    changed=(rank!=orig.argmax(2)).sum(),rank=right.sum(),unknown=fail.sum(),
                    attracting=(counts>0).sum(),maximum=counts.max()))
    old=[r for r in table('probe-gallery') if r['arm']=='cyclic']
    new=[r for r in gs.rows if r['arm']=='cyclic']
    assert len(old)==len(new)==64
    assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items() if k!='arm')
    assert len(gs.rows)==64*len(configs) and len(gs.audit)==4*len(configs)
    for a in gs.audit:
        if a['role']=='hindsight':
            rows=[r for r in gs.rows if r['scope']=='all' and r['fold']==a['fold'] and r['arm']==a['arm']]
            def total(key):
                return sum(r[key] for r in rows)
            assert all(total(k)==a[k] for k in ['known','absent','pairs'])
            if total('unknown')<=a['budget'] and total('false_pairs')<=a['cap']:
                assert total('correct')<=a['correct']
    save(ROOT/'probe-template.csv',gs.rows)
    save(ROOT/'probe-template-audit.csv',gs.audit)
    save(ROOT/'probe-template-rank.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
