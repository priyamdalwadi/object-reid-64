"""Run from CameraLab after gate_sweep and side_delta_extract."""
import gate_sweep as gs
from query_margin import (prepare,combine,normalize,np,ROOT,table,save,threadpool_limits,
                          head,FIELDS,project,batch,residuals)

from segment import decode


def expand(model,bank,res,d):
    export=[]
    full=batch(model,bank,res,dict(d,lab=d['lab'][:,:16]),[],export)['centroid']
    (blob,_),=export
    g=np.frombuffer(blob,'u1').reshape(-1,64)
    step=decode(g[:,24:32]).reshape(-1,4,4)
    y=d['lab'][1::2,16:48].astype(float).reshape(-1,4,2,4)
    thin=d['lab'][1::2,-1].astype(bool)
    valid=(y[:,:,:,0]>0).all(2)
    ok=valid[:,None]&(g[None,:,48::4]>0)
    n=np.maximum(1,ok.sum(2))
    def err(delta):
        return (np.log1p(abs(delta))*ok[...,None]).sum(2)/n[...,None]
    def features(v):
        z=(v[:,None,:,0]-v[:,None,:,1])/2
        a,b=err(z-step),err(z+step)
        diff=(a.sum(2)-b.sum(2))[...,None]
        return np.where(diff<0,a,np.where(diff>0,b,(a+b)*.5)),err(abs(z)-abs(step))
    signed,magnitude=features(y)
    assert all(np.array_equal(a,b) for a,b in zip((signed,magnitude),features(y[:,:,::-1])))
    a,b=full
    out=dict(full=full,secondary=(a,np.dstack([b,signed])),
             signed=(np.dstack([a,signed]),np.dstack([b,signed])),
             magnitude=(np.dstack([a,magnitude]),np.dstack([b,magnitude])))
    return out,thin,valid,ok


def run():
    cache=np.load(ROOT/'side-delta.npy')
    def attach(d,i):
        assert np.array_equal(d['lab'],cache[i,:16])
        return dict(d,lab=cache[i])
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
            gate=gs.audit[-2]
            assert gate['role']=='cal'
            for key,(s,m,c,right,probe) in tests.items():
                if arm=='full':
                    control[key]=s,right,gate['t']
                if arm=='secondary':
                    assert np.array_equal(s,control[key][0]) and np.array_equal(right,control[key][1])
                    assert np.array_equal(s>=control[key][2],control[key][0]>=control[key][2])
                _,thin,valid,ok=data[key]
                idx=2*probe+np.arange(probe.shape[1])%2
                accept=(s.max(2)>=gate['t'])&(c>=gate['h'])
                for h in [0,1]:
                    group=thin[idx]==h
                    known=group[:,:44]
                    absent=group[:,44:]
                    paired.append(dict(fold=fold,category=key[0],start=key[1],arm=arm,thin=h,
                        known=known.sum(),correct=(known&right&accept[:,:44]).sum(),
                        wrong=(known&~right&accept[:,:44]).sum(),absent=absent.sum(),
                        unknown=(absent&accept[:,44:]).sum(),pairs=(m&group[...,None]).sum(),
                        false_pairs=(m&group[...,None]&(s>=gate['t'])).sum(),
                        bands=valid[thin==h].size,missing=(~valid[thin==h]).sum(),
                        empty=(~ok[thin==h].any(2)).sum(),comparisons=ok[thin==h].shape[0]*len(s)))
    old=[r for r in table('gate-sweep') if r['arm']=='centroid']
    new=[r for r in gs.rows if r['arm']=='full']
    assert len(old)==len(new)==64
    for a,b in zip(old,new):
        assert all(str(v)==a[k] for k,v in b.items() if k!='arm')
    assert len(gs.rows)==256 and len(gs.audit)==16
    save(ROOT/'side-delta.csv',gs.rows)
    save(ROOT/'side-delta-audit.csv',gs.audit)
    save(ROOT/'side-delta-paired.csv',paired)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
