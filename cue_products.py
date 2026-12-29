"""Run from CameraLab after pair_quality and winner_quality."""
from pair_quality import (split,samples,enrich,regression,gs,np,ROOT,table,save,
                          threadpool_limits,Pairs,train,design,combine)
from winner_quality import train as verify,design as transform,inputs,step
from winner_residual import Winner


class Both(Pairs):
    def add(self,entry,d,a,b,*args):
        super().add(entry,d,a,b,*args)
        Winner().add(entry,d,a,b,*args)


def rerank(v,config):
    (_,_,_,_,probe),x,y=v
    mean,sd,interact,params,second=config
    assert second=='secondary'
    z=y['raw']+design(y['fields'],mean,sd,interact)@params[:-1]+params[-1]
    block=combine(z,y['secondary'])[0]['scaled_score']
    s,m,c,right,i=block
    assert np.array_equal(probe,i) and np.isfinite(c).all()
    idx=2*probe+np.arange(len(x))%2
    win=(np.arange(len(s))[:,None]+s.argmax(2))%len(s)
    assert np.array_equal(s.max(2),z[idx,win])
    changed=win!=y['win']
    pair=y['fields'][idx,win,:30]
    assert np.array_equal(pair[~changed],y['pair'][~changed])
    fresh=block,x,dict(y,win=win,pair=pair,raw=z)
    return fresh,changed


def update(v,config,mu,coef,predict=None):
    fresh,changed=rerank(v,config)
    (s,m,c,right,probe),x,_=fresh
    idx=2*probe+np.arange(len(x))%2
    delta=(x-mu)@coef if predict is None else predict(x)
    features,_=inputs(fresh,delta)
    raw=s-delta[idx,0,None]
    conf=c-delta[idx,1]
    assert np.array_equal(features[:,:,0],conf)
    assert np.array_equal(features[:,:,1],raw.max(2))
    xq=np.dstack([features[:,:,1:],np.log1p(step(fresh))])
    return (raw,m,conf,right,probe),xq,changed


def run():
    prefix='cue-products'
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Both()):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        primary=train(source,target,ids,center,mu,maps['both'],fold,checks,products=True)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        secondary,mn,sd=verify(source,target,ids,center,mu,maps['both'],fold,[],spins)
        before={}
        for name in [n for n in primary if n.endswith('_secondary')]:
            def prepare(v):
                return update(v,primary[name],mu,maps['both'])
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode,weight in [('zero',0),('spread',1)]:
                arm=name if not weight else name.removesuffix('_secondary')+'_'+mode+'_'+str(weight)
                def adjust(v):
                    (s,m,c,right,probe),xq,_=v
                    if not weight:
                        return v[0]
                    a=transform(xq,mn,sd,mode)
                    width=min(34,a.shape[2])
                    a[:,:,:width]=xq[:,:,:width]
                    return s,m,c+weight*(a@secondary[mode]),right,probe
                tests={k:adjust(v) for k,v in data.items()}
                gs.observe(fold,arm,list(map(adjust,training)),tests)
                gate=gs.audit[-2]
                for k,(s,m,c,right,probe) in tests.items():
                    ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                    hit=ok[:,:44]&right
                    err=ok[:,44:]
                    key=name.split('_')[0],weight,k
                    if name.count('_')==1:
                        before[key]=hit,err,s,right
                    oldhit,olderr,raw,rank=before[key]
                    assert len(panels[k][2]['blob'])==64*len(s)
                    changed=raw.argmax(2)!=s.argmax(2)
                    for h in [0,1]:
                        a,b=changed[:,:44]==h,changed[:,44:]==h
                        logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],switched=h,score_sd=s.std(),
                            known=a.sum(),absent=b.sum(),rank=(right&a).sum(),
                            correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                            unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
    save(ROOT/f'{prefix}-fit.csv',checks)
    for control in ['all96_secondary','mine96_secondary','all96_spread_1','mine96_spread_1']:
        old=[r for r in table('pair-stack') if r['arm']==control]
        new=[r for r in gs.rows if r['arm']==control]
        assert len(old)==len(new)==64
        assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    assert len(gs.rows)==1024 and len(gs.audit)==64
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
