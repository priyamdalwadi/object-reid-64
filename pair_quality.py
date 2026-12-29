"""From CameraLab after winner_quality and probe_gallery."""
from winner_residual import (split,deletion,samples,enrich,regression,gs,np,ROOT,table,save,
                             threadpool_limits,solve)
from segment import decode
from dual_gate import combine


class Pairs:
    def fit(self,*args):
        pass

    def add(self,entry,d,a,b,*args):
        _,x,y=entry
        buf=np.frombuffer(y['blob'],'u1').reshape(-1,64)
        valid=buf[:,48::4]>0
        diff=abs(decode(buf[:,24:32])).reshape(-1,4,4)
        assert not diff[~valid].any()
        size=diff.sum((1,2))/(4*np.maximum(1,valid.sum(1)))
        aspect=np.broadcast_to(x[:,:1],a.shape[:2])
        spread=np.broadcast_to(np.log1p(size),a.shape[:2])
        y['fields']=np.dstack([a,b,aspect,spread])


def weights(v,hard):
    (s,m,c,right,probe),x,y=v
    n=len(s)
    mate=np.arange(2*n)[:,None]//2==np.arange(n)
    if hard:
        i=2*probe[:,44:]+np.arange(2*n-44)%2
        j=(np.arange(n)[:,None]+s[:,44:].argmax(2))%n
        assert not mate[i,j].any()
        assert np.array_equal(y['raw'][i,j],s[:,44:].max(2))
        w=np.zeros_like(mate,float)
        np.add.at(w,(i,j),1/(n-22))
    else:
        w=(~mate)/(n-1)
    assert np.allclose(w.sum(1),1) and not w[mate].any()
    return mate,.5*(w+mate)


def design(x,mu,sd,interact):
    z=(x-mu)/sd
    if not interact:
        return z
    base=np.concatenate([z,z*np.tanh(z[...,30:31]),z*np.tanh(z[...,31:32])],axis=-1)
    if interact is True:
        return base
    u=np.tanh(z[...,:30])
    if interact=='square':
        extra=u*u
    else:
        assert interact in ('scaled','full')
        i,j=np.triu_indices(30)
        assert len(set(zip(i,j)))==len(i)==465
        extra=u[...,i]*u[...,j]
        if interact=='scaled':
            extra/=np.sqrt(30)
    return np.concatenate([base,extra],axis=-1)


def train(source,target,ids,center,mu,coef,fold,checks,products=False,scaled_only=False):
    out,full=deletion(source,target,ids,center)
    assert np.allclose(full,(np.vstack([v[1] for v in source+target])-mu)@coef,atol=1e-8)
    configs={'cyclic':None}
    for hard in ([False] if scaled_only else [False,True]):
        start=0
        data=[]
        for j,v in enumerate(source+target):
            _,x,y=v
            truth,w=weights(v,hard)
            w*=126/(504 if j<len(source) else len(out)-504)
            offset=y['raw']-out[start:start+len(x),0,None]
            start+=len(x)
            keep=w>0
            data.append([a[keep] for a in [y['fields'],truth,w,offset]])
        x,t,w,z=map(np.concatenate,zip(*data))
        assert start==len(out) and np.isclose(w[t].sum(),126) and np.isclose(w[~t].sum(),126)
        mean=np.average(x,axis=0,weights=w)
        sd=np.sqrt(np.average((x-mean)**2,axis=0,weights=w))
        sd[sd<1e-12]=1
        for interact in ([True,'scaled','full','square'] if products else [False,True]):
            if scaled_only and interact not in [True,'scaled']:
                continue
            a=design(x,mean,sd,interact)
            params,grad,nit=solve(a,t,w,z)
            name=('mine' if hard else 'all')+str(a.shape[1])
            if products:
                if interact is True:
                    ref=params
                else:
                    name=name[:4]+'96_'+interact if hard else 'all96_'+interact
                    zero=np.pad(ref[:-1],(0,a.shape[1]-96))
                    assert np.allclose(a@zero,design(x,mean,sd,True)@ref[:-1])
            checks.append(dict(fold=fold,model=name,gradient=grad,iterations=nit,
                               positive=t.sum(),negative=(~t).sum(),norm=np.linalg.norm(params[:-1])))
            for second in ['secondary','raw']:
                configs[name+'_'+second]=mean,sd,interact,params,second
    return configs


def run():
    prefix,control,prior='pair-quality','cyclic','probe-gallery'
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Pairs()):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        configs=train(source,target,ids,center,mu,maps['both'],fold,checks)
        before={}
        for arm,config in configs.items():
            def adjust(v):
                (s,m,c,right,probe),x,y=v
                shift=(x-mu)@maps['both']
                idx=2*probe+np.arange(len(x))%2
                if config is None:
                    z=y['raw']
                    second='secondary'
                else:
                    mean,sd,interact,params,second=config
                    z=y['raw']+design(y['fields'],mean,sd,interact)@params[:-1]+params[-1]
                choice='scaled_score' if second=='secondary' else 'replace'
                r,mask,confidence,correct,i=combine(z,y['secondary'])[0][choice]
                assert np.array_equal(mask,m) and np.array_equal(i,probe)
                raw=r-shift[idx,0,None]
                assert np.array_equal(raw.argmax(2),r.argmax(2))
                win=(np.arange(len(s))[:,None]+r.argmax(2))%len(s)
                gap=r.max(2)-np.partition(r,-2,axis=2)[:,:,-2]
                assert np.array_equal(correct,(win[:,:44]==probe[:,:44])&(gap[:,:44]>0))
                score=confidence-shift[idx,int(second=='secondary')]
                base=(y['secondary'] if second=='secondary' else z)[idx,win]
                assert np.allclose(score,np.where(gap>0,base+.5*gap-shift[idx,int(second=='secondary')],-np.inf))
                if config is None:
                    assert np.array_equal(s,r) and np.array_equal(c,confidence)
                return raw,m,score,correct,probe
            tests={k:adjust(v) for k,v in panels.items()}
            gs.observe(fold,arm,list(map(adjust,cal)),tests)
            gate=gs.audit[-2]
            for k,(s,m,c,right,probe) in tests.items():
                idx=2*probe+np.arange(probe.shape[1])%2
                thin=panels[k][1][idx,0]<np.log(.5)
                ok=(s.max(2)>=gate['t'])&(c>=gate['h'])

                hit=ok[:,:44]&right
                err=ok[:,44:]
                blob=panels[k][2]['blob']
                if arm==control:
                    before[k]=hit,err,blob,s.argmax(2)
                oldhit,olderr,old,raw=before[k]
                assert old==blob and len(blob)==64*len(s)
                changed=raw!=s.argmax(2)
                for h in [0,1]:
                    a,b=thin[:,:44]==h,thin[:,44:]==h
                    logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h,
                        known=a.sum(),absent=b.sum(),rank=(right&a).sum(),changed=(changed&(thin==h)).sum(),
                        correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                        unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
    save(ROOT/f'{prefix}-fit.csv',checks)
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
