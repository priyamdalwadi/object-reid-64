"""From CameraLab after probe_encoder."""
from probe_gallery import samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits
from probe_encoder import Encoder
from bit_rival import bits


def learn(source,target,name,ridge):
    def inputs(v):
        x=v[1][:,1:-1] if name=='dual' else v[2]['uni']
        assert np.allclose(np.linalg.norm(x,axis=1),1)
        return x
    group=source+target
    x=np.vstack(list(map(inputs,group)))
    y=np.vstack([bits(v[2]).repeat(2,axis=0) for v in group])
    assert len(x)==len(y) and sum(len(v[1]) for v in source)==504
    w=np.r_[np.full(504,.25),np.full(len(x)-504,126/(len(x)-504))]
    mu=np.average(x,axis=0,weights=w)
    a=x-mu
    b=y-np.average(y,axis=0,weights=w)
    g=(a.T*w)@a+ridge*np.eye(a.shape[1])
    rhs=(a.T*w)@b
    coef=np.linalg.solve(g,rhs)
    assert np.allclose(g@coef,rhs)
    def score(v):
        pred=(inputs(v)-mu)@coef
        norm=np.linalg.norm(pred,axis=1,keepdims=True)
        sim=(pred/np.where(norm==0,1,norm))@bits(v[2]).T/np.sqrt(320)
        assert np.isfinite(sim).all() and abs(sim).max()<=1.000001
        return sim
    return score


def run():
    prefix,control,prior='predict-bits','cyclic','probe-gallery'
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
    encoder=Encoder()
    encoder.mode='original'
    for fold,source,target,cal,panels in samples([.5],enrich,np.arange(6024)[:,None],
                                              records=True,hook=encoder,adapter=encoder):
        def select(group):
            return [(b,x[:, :-1],y['cyclic']) for b,x,y in group]
        maps,mu,_=regression(select(source),select(target),.1,True)
        configs={control:(None,0)}
        for name in ['dual','uni']:
            for ridge in [.1,1]:
                score=learn(source,target,name,ridge)
                for role,data in [('source',source),('bank',target),('cal',cal),('dev',panels.values())]:
                    pos,neg=[],[]
                    for v in data:
                        sim=score(v)
                        i=np.arange(len(sim))
                        pos.extend(sim[i,i//2])
                        sim[i,i//2]=-np.inf
                        neg.extend(sim.max(1))
                    checks.append(dict(fold=fold,model=name,ridge=ridge,role=role,n=len(pos),
                                       mate=np.mean(pos),rival=np.mean(neg)))
                for weight in [2,5]:
                    configs[f'{name}_{ridge}_{weight}']=score,weight
        before={}
        for arm,(score,weight) in configs.items():
            def adjust(v):
                (s,m,c,right,probe),x,y=v
                idx=2*probe+np.arange(len(x))%2
                win=(np.arange(len(s))[:,None]+s.argmax(2))%len(s)
                assert np.array_equal(y['raw'][idx,win],s.max(2))
                shift=(x[:,:-1]-mu)@maps['both']
                raw=s-shift[idx,0,None]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                extra=weight*score(v)[idx,win] if weight else 0
                return raw,m,c-shift[idx,1]+extra,right,probe
            tests={k:adjust(v) for k,v in panels.items()}
            gs.observe(fold,arm,list(map(adjust,cal)),tests)
            gate=gs.audit[-2]
            if arm==control:
                fixed=gate
            for k,(s,m,c,right,probe) in tests.items():
                idx=2*probe+np.arange(probe.shape[1])%2
                thin=panels[k][1][idx,0]<np.log(.5)
                ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                frozen=(s.max(2)>=fixed['t'])&(c>=fixed['h'])
                hit=ok[:,:44]&right
                err=ok[:,44:]
                blob=panels[k][2]['blob']
                if arm==control:
                    before[k]=hit,err,blob,s
                oldhit,olderr,old,raw=before[k]
                assert old==blob and len(blob)==64*len(s) and np.array_equal(raw,s)
                for h in [0,1]:
                    a,b=thin[:,:44]==h,thin[:,44:]==h
                    logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h,
                        frozen_hit=(a&frozen[:,:44]&right).sum(),frozen_err=(b&frozen[:,44:]).sum(),
                        correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                        unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
    save(ROOT/f'{prefix}-alignment.csv',checks)
    old=[r for r in table(prior) if r['arm']==control]
    new=[r for r in gs.rows if r['arm']==control]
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
    save(ROOT/f'{prefix}.csv',gs.rows)
    save(ROOT/f'{prefix}-audit.csv',gs.audit)
    save(ROOT/f'{prefix}-paired.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
