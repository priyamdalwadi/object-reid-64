"""From CameraLab after cue_products."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,
                        threadpool_limits,Both,train,verify,transform,update,rerank)


from rival_angles import calibration


from cue_rivals import rivals
from winner_residual import solve

MODES={'base':(), 'gap':(1,), 'top':(0,), 'both':(1,0)}


def interaction(z,mode):
    assert z.shape[-1]==123
    cues=np.concatenate([z[...,:34],z[...,67:]],axis=-1)
    assert cues.shape[-1]==90
    return np.concatenate([z]+[cues*np.tanh(z[...,i:i+1]) for i in MODES[mode]],axis=-1)


def fit_extra(key,aug,t,w,offset,sd,configs,checks,fold):
    for mode in ['gap','top','both']:
        inputs=interaction(aug,mode)
        p,g,n=solve(inputs,t,w,offset)
        checks.append(dict(fold=fold,arm=key+'_'+mode,gradient=g,iterations=n,
                           norm=np.linalg.norm(p[:-1]),width=inputs.shape[1]))
        p[:34]/=sd
        configs[key,mode]=p[:-1]


def run():
    prefix='lead-quality'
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
        before={}
        for name in ['all96_scaled_secondary']:
            def prepare(v):
                return (*update(v,primary[name],mu,maps['both']),rivals(rerank(v,primary[name])[0]))
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode,kind in [(q,k) for q in extra for k in MODES]:
                base=mode if kind=='base' else mode+'_'+kind
                ref,mean,std=secondary[mode]
                slopes=ref if kind=='base' else secondary[mode,kind]
                def score(xq,deltas):
                    a=np.dstack([transform(xq,mn,sd,'spread'),(deltas[mode]-mean)/std])
                    b=interaction(a,kind)
                    b[:,:,:34]=xq
                    assert np.allclose(b@np.pad(ref,(0,len(slopes)-len(ref))),b[:,:,:123]@ref)
                    return b@slopes
                def adjust(v):
                    (s,m,c,right,probe),xq,_,deltas=v
                    return s,m,c+score(xq,deltas),right,probe
                tests={k:adjust(v) for k,v in data.items()}
                blocks=list(map(adjust,training))
                assert len(blocks)==24
                for count,div in [(4,2000)]:
                    arm=base if count==1 else base+'_'+str(div)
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
                        assert np.array_equal(raw,s) and np.array_equal(rank,right)
                        seen.update((k[0],int(i)) for i in probe[:,44:][err])
                        changed=data[k][2]
                        xq=data[k][1]
                        perturb=xq.copy()
                        perturb[:,:,1]+=1e-5
                        dec=(score(perturb,data[k][3])+data[k][0][2]+.5e-5)<c
                        for h in [0,1]:
                            a,b=changed[:,:44]==h,changed[:,44:]==h
                            logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],switched=h,
                                negative=dec[changed==h].sum(),top_z=((xq[:,:,0]-mn[0])/sd[0])[changed==h].sum(),
                                gap_z=((xq[:,:,1]-mn[1])/sd[1])[changed==h].sum(),
                                known=a.sum(),absent=b.sum(),rank=(right&a).sum(),
                                correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                                unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
                    gate.update(cal_products=len(failed),test_products=len(seen))
                    gs.audit[-1].update(cal_products='',test_products='')
    save(ROOT/f'{prefix}-fit.csv',checks)
    for control in ['margin_2000','rank_2000']:
        old=[r for r in table('cue-rivals') if r['arm']==control]
        new=[r for r in gs.rows if r['arm']==control]
        assert len(old)==len(new)==64
        assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==512 and len(gs.audit)==32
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
