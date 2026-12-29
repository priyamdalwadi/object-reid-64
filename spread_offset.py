"""From CameraLab after cue_products."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,
                        threadpool_limits,Both,train,verify,transform,update,rerank)


from rival_angles import calibration


from cue_rivals import rivals
from winner_residual import solve

from lead_quality import interaction


def fit_extra(key,aug,t,w,offset,sd,configs,checks,fold):
    p,g,n=solve(interaction(aug,'gap'),t,w,offset)
    p[:34]/=sd
    configs[key,'gap']=p[:-1]


def separation(v):
    (s,_,c,_,probe),x,y=v
    idx=2*probe+np.arange(len(x))%2
    def avg(a,b,expected):
        n=np.bincount(b.ravel())
        assert (n==expected).all()
        return np.bincount(b.ravel(),weights=a.ravel())/n
    raw=s.max(2)
    absent=np.stack([avg(a[:,44:],idx[:,44:],len(s)-22) for a in [raw,c]],1)
    q=idx[:,:44]
    true=y['raw'][q,q//2]
    lead=true-np.where(v[0][1][:,:44],s[:,:44],-np.inf).max(2)
    present=np.stack([avg(a,q,22) for a in [true,y['secondary'][q,q//2]+.5*lead]],1)
    assert np.allclose((present+absent)/2,y['cyclic'])
    return v[0],x,present-absent


def run(observer=None):
    prefix='spread-offset'
    expand=calibration()
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Both(),cal_views=expand):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        primary=train(source,target,ids,center,mu,maps['both'],fold,[],products=True)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        blocks=list(map(rivals,source+target))
        extra={key:np.vstack([b[key].reshape(-1,b[key].shape[-1]) for b in blocks]) for key in ('margin','rank')}
        secondary,mn,sd=verify(source,target,ids,center,mu,maps['both'],fold,checks,spins,extra,fit_extra)
        gap,origin,_=regression(list(map(separation,source)),list(map(separation,target)),.1,True)
        assert np.array_equal(mu,origin)
        before={}
        for name in ['all96_scaled_secondary']:
            def prepare(v):
                return (*update(v,primary[name],mu,maps['both']),rivals(rerank(v,primary[name])[0]))
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode in extra:
                if observer and mode!='margin':
                    continue
                _,mean,std=secondary[mode]
                slopes=secondary[mode,'gap']
                def predict(v,entry):
                    (s,m,c,right,probe),xq,_,deltas=v
                    a=np.dstack([transform(xq,mn,sd,'spread'),(deltas[mode]-mean)/std])
                    b=interaction(a,'gap')
                    b[:,:,:34]=xq
                    x=entry[1]
                    shift=(x-origin)@gap['both']
                    idx=2*probe+np.arange(len(x))%2
                    return (s,m,c+b@slopes,right,probe),shift[idx]
                views={k:predict(v,panels[k]) for k,v in data.items()}
                cb=[predict(v,e) for v,e in zip(training,cal)]
                for kind,w in [('base',0)]+[(t,w) for t in ['conf','both'] for w in [.125,.25,.5]]:
                    def adjust(v):
                        (s,m,c,right,probe),shift=v
                        z=s-w*shift[:,:,0,None] if kind=='both' else s
                        assert np.array_equal(z.argmax(2),s.argmax(2))
                        assert np.allclose(z-z[:,:,:1],s-s[:,:,:1])
                        return z,m,c-w*shift[:,:,1],right,probe
                    blocks=list(map(adjust,cb))
                    tests={k:adjust(v) for k,v in views.items()}
                    count,div=4,2000
                    arm=mode+'_gap_2000' if not w else mode+'_'+kind+str(w)
                    if observer:
                        if arm=='margin_conf0.5':
                            observer(fold,arm,tests)
                        continue
                    gs.observe(fold,arm,blocks[:6*count],tests,count,div)
                    gate=gs.audit[-2]
                    failed=set()
                    for j,(s,_,c,_,probe) in enumerate(blocks[:6*count]):
                        bad=((s.max(2)>=gate['t'])&(c>=gate['h']))[:,44:]
                        failed.update((j%6,int(i)) for i in probe[:,44:][bad])
                    seen=set()
                    for k,(s,m,c,right,probe) in tests.items():
                        ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                        hit=ok[:,:44]&right
                        err=ok[:,44:]
                        key=k,count
                        if kind=='base':
                            before[key]=hit,err,s,right
                        oldhit,olderr,raw,rank=before[key]
                        assert len(panels[k][2]['blob'])==64*len(s)
                        assert np.array_equal(rank,right)
                        seen.update((k[0],int(i)) for i in probe[:,44:][err])
                        shift=views[k][1][:,:,1]
                        hard=shift<0
                        for h in [0,1]:
                            a,b=hard[:,:44]==h,hard[:,44:]==h
                            conf=views[k][0][2][:,44:][b]
                            logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],hard=h,
                                false_pairs=((s>=gate['t'])&m&(hard==h)[:,:,None]).sum(),
                                pairs=(m&(hard==h)[:,:,None]).sum(),
                                shift_sd=shift.std(),conf_sd=views[k][0][2].std(),
                                tail=np.quantile(conf,.99) if conf.size else '',
                                known=a.sum(),absent=b.sum(),rank=(right&a).sum(),
                                correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                                unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
                    gate.update(cal_products=len(failed),test_products=len(seen))
                    gs.audit[-1].update(cal_products='',test_products='')
    if observer:
        return
    save(ROOT/f'{prefix}-fit.csv',checks)
    for control in ['margin_gap_2000','rank_gap_2000']:
        old=[r for r in table('lead-quality') if r['arm']==control]
        new=[r for r in gs.rows if r['arm']==control]
        assert len(old)==len(new)==64
        assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==896 and len(gs.audit)==56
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
