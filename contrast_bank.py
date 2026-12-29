"""Run from CameraLab after gate_sweep and supplement."""
import gate_sweep as gs
from query_margin import (prepare,combine,normalize,np,ROOT,table,save,threadpool_limits,
                          head,FIELDS,project,batch,residuals)

LEVELS=np.array([0,1,2,4,8,16,32,64])


def texture(v):
    both=(v>0).sum(1)
    mean=v.sum(1)/np.maximum(1,both)
    delta=np.where(both==2,abs(v[:,0]-v[:,1])/2,0)
    code=np.rint((np.maximum(mean,1)-1)*31/254).astype('u1')
    step=abs(delta[...,None]-LEVELS).argmin(2).astype('u1')
    return np.rint(mean).astype('u1'),code*8,code*8+step,(delta>64).sum()


def expand(model,bank,res,d):
    export=[]
    full=batch(model,bank,res,dict(d,lab=d['lab'][:,:16]),[],export)['centroid']
    (blob,q),=export
    g=np.frombuffer(blob,'u1').reshape(-1,64)
    v=d['lab'][:,16:].astype(float)
    pair=v[::2].reshape(-1,2,4)
    avg,center,interval,saturated=texture(pair)
    assert all(np.array_equal(a,b) for a,b in zip(texture(pair),texture(pair[:,::-1])))
    y=v[1::2,None]
    support=(g[None,:,48::4]>0)&(y>0)
    assert np.array_equal(avg>0,g[:,48::4]>0)
    n=support.sum(2)
    assert n.min()>0
    def dist(err):
        val=np.where(support,np.log1p(err),0)
        stats=[val.sum(2)/n]
        sorted_v=np.sort(np.where(support,val,np.inf),axis=2)
        for f in [.5,.75]:
            idx=np.rint((n-1)*f).astype(int)
            stats.append(np.take_along_axis(sorted_v,idx[:,:,None],axis=2)[:,:,0])
        return np.dstack(stats)
    out={'full':full}
    for arm,code in [('pad',0),('mean8',avg),('mean5',center),('interval',interval),('scaled',interval)]:
        buf=g.copy()
        buf[:,20:24]=code
        packed=buf.tobytes()
        assert len(packed)==64*len(g)
        r=np.frombuffer(packed,'u1').reshape(-1,64)
        assert np.array_equal(r[:,:20],g[:,:20]) and np.array_equal(r[:,24:],g[:,24:])
        bits=2*np.unpackbits(r[:,:20],axis=1).astype(float)-1
        z=normalize(q[:,:160])@bits.T/np.sqrt(160)
        a,b=[x.copy() for x in full]
        a[:,:,0]=b[:,:,0]=z
        if arm=='pad':
            out[arm]=a,b
            continue
        field=r[:,20:24]
        mu=field.astype(float) if arm=='mean8' else 1+(field>>3).astype(float)*254/31
        spread=LEVELS[field&7]
        err=abs(y-mu)
        if arm=='interval':
            err=abs(y-np.clip(y,np.maximum(1,mu-spread),np.minimum(255,mu+spread)))
        out[arm]=np.dstack([a,dist(err)]),np.dstack([b,dist(err/(1+spread) if arm=='scaled' else err)])
    assert np.array_equal(out['mean5'][0],out['scaled'][0])
    return out,spread.mean(1)>=2,saturated


def run():
    texture_cache=np.load(ROOT/'band-grad.npy')
    assert texture_cache.shape==(6024,5,4)
    def attach(d,i):
        assert np.array_equal(d['lab'][:,3::4],texture_cache[i,0])
        return dict(d,lab=np.column_stack([d['lab'],texture_cache[i,3]]))
    model,transforms,train,cal,halves=prepare(attach)
    gs.rows,gs.audit=[],[]
    paired=[]
    for fold in range(2):
        for key in ['low','sig']:
            model[key+'_proj']=transforms[fold,'blend',key]
        bank={}
        for k,_,width in FIELDS:
            raw=np.vstack([d[k] for (_,angle),d in halves[1-fold].items() if angle==0])
            bank[k]=normalize(project(model,k,raw)[:,:width]).astype(float)
        res=residuals(bank)
        def make(d):
            return expand(model,bank,res,d)
        fitted=make(train)[0]
        calibration=[make(d)[0] for d in cal]
        data={k:make(d) for k,d in halves[fold].items()}
        control={}
        for arm,(x,y) in fitted.items():
            primary,secondary=head(x),head(y)
            def score(v):
                a,b=v[arm]
                return combine(primary(a),secondary(b))[0]['scaled_score']
            tests={k:score(v[0]) for k,v in data.items()}
            gs.observe(fold,arm,list(map(score,calibration)),tests)
            if arm not in ('mean5','interval','scaled'):
                continue
            gate=gs.audit[-2]
            assert gate['role']=='cal'
            for key,(s,m,c,right,probe) in tests.items():
                ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                hit=ok.copy()
                hit[:,:44]&=right
                high=data[key][1][(np.arange(len(s))[:,None]+s.argmax(2))%len(s)]
                if arm=='mean5':
                    control[key]=hit
                prev=control[key]
                for h in [0,1]:
                    gain=(high==h)&hit&~prev
                    loss=(high==h)&~hit&prev
                    paired.append(dict(fold=fold,category=key[0],start=key[1],arm=arm,high=h,
                        gained=gain[:,:44].sum(),lost=loss[:,:44].sum(),
                        new_false=gain[:,44:].sum(),prevented=loss[:,44:].sum(),
                        unknown=(hit[:,44:]&(high[:,44:]==h)).sum(),
                        saturated=data[key][2] if h==0 else 0,bands=4*len(s) if h==0 else 0))
    old=[r for r in table('gate-sweep') if r['arm']=='centroid']
    new=[r for r in gs.rows if r['arm']=='full']
    assert len(old)==len(new)==64
    for a,b in zip(old,new):
        assert all(str(v)==a[k] for k,v in b.items() if k!='arm')
    assert len(gs.rows)==384 and len(gs.audit)==24
    save(ROOT/'contrast-bank.csv',gs.rows)
    save(ROOT/'contrast-bank-audit.csv',gs.audit)
    save(ROOT/'contrast-bank-paired.csv',paired)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
