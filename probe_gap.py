"""Run in CameraLab after probe_split."""
from probe_offset import samples,regression,gs,np,table,ROOT,save,threadpool_limits
from gallery_center import scores


def enrich(entry,z,u,bonus):
    (s,m,c,right,probe),x,y=entry
    secondary=scores(u,0)[0]
    n=len(s)
    idx=2*probe+np.arange(2*n)%2
    winner=s.argmax(2)
    keep=np.arange(22)!=winner[:,:,None]
    raw,other=[a[keep].reshape(n,2*n,21) for a in (s,secondary)]
    ctx=np.stack([raw.mean(2),raw.std(2),other.mean(2),other.std(2),
                  raw.max(2),other.max(2)],axis=-1)
    assert np.allclose(raw.max(2),np.sort(s,axis=2)[:,:,-2])
    assert np.isfinite(c).all()
    assert np.allclose(c,secondary[~keep].reshape(n,2*n)+.5*(s.max(2)-raw.max(2)))
    gap=s.max(2)-raw.max(2)
    assert (gap>0).all()
    c=secondary[~keep].reshape(n,2*n)+bonus(gap)
    q=idx[:,:44]
    assert np.array_equal(m[:,:44],np.broadcast_to(
        np.arange(22)!=np.arange(44)[:,None]//2,(n,44,22)))
    known=z[q,q//2]
    lead=known-np.where(m[:,:44],s[:,:44],-np.inf).max(2)
    genuine=u[q,q//2]+bonus(lead)
    def avg(v,i):
        counts=np.bincount(i.ravel())
        assert np.all(counts==v.shape[1]//2)
        return np.bincount(i.ravel(),weights=v.ravel())/counts
    y['cyclic']=.5*np.column_stack([avg(known,q)+avg(s[:,44:].max(2),idx[:,44:]),
                                  avg(genuine,q)+avg(c[:,44:],idx[:,44:])])
    y['ctx']=ctx
    return (s,m,c,right,probe),x,y


def run():
    gs.rows,gs.audit=[],[]
    logs=[]
    configs=dict(cyclic=lambda g:.5*g,quarter=lambda g:.25*g,none=lambda g:0*g,
                 cap4=lambda g:.5*np.clip(g,-4,4),cap8=lambda g:.5*np.clip(g,-8,8),
                 soft=lambda g:.5*g/(1+abs(g)/8))
    for fold,source,target,cal,panels in samples([.5],records=True):
        prev={}
        for arm,bonus in configs.items():
            def transform(v):
                return enrich(v,v[2]['raw'],v[2]['secondary'],bonus)
            def select(group):
                return [(b,x,y['cyclic']) for b,x,y in map(transform,group)]
            maps,mu,_=regression(select(source),select(target),.1,True)
            if arm=='cyclic':
                reference=maps['both'][:,0]
            assert np.array_equal(maps['both'][:,0],reference)
            def adjust(v):
                (s,m,c,right,probe),x,_=transform(v)
                idx=2*probe+np.arange(len(x))%2
                shift=(x-mu)@maps['both']
                raw=s-shift[idx,0,None]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                return raw,m,c-shift[idx,1],right,probe
            tests={k:adjust(v) for k,v in panels.items()}
            gs.observe(fold,arm,list(map(adjust,cal)),tests)
            gate=gs.audit[-2]
            for key,(s,m,c,right,probe) in tests.items():
                ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                hit=ok[:,:44]&right
                err=ok[:,44:]
                gap=s.max(2)-np.sort(s,axis=2)[:,:,-2]
                if arm=='cyclic':
                    prev[key]=hit,err,s
                oldhit,olderr,orig=prev[key]
                assert np.array_equal(orig,s)
                bins=np.digitize(gap,[4,8])
                for i in range(3):
                    a,b=bins[:,:44]==i,bins[:,44:]==i
                    logs.append(dict(fold=fold,arm=arm,category=key[0],start=key[1],bin=i,
                        gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                        added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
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
    save(ROOT/'probe-gap.csv',gs.rows)
    save(ROOT/'probe-gap-audit.csv',gs.audit)
    save(ROOT/'probe-gap-paired.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
