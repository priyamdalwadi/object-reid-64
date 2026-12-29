"""Run from CameraLab after probe_gallery."""
from probe_gallery import samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits
from segment import decode
from time import perf_counter


def compare(head,query,lab,blob):
    buf=np.frombuffer(blob,'u1').reshape(-1,64)
    step=decode(buf[:,24:32]).reshape(-1,4,4)
    g=buf[:,48:].reshape(-1,4,4)
    y=lab.reshape(-1,4,4).astype(float)
    valid=(g[None,:,:,0]>0)&(y[:,None,:,0]>0)
    n=valid.sum(2)
    assert n.min()>0 and query.shape==(len(y),320)
    x=np.empty((*n.shape,15))
    for j,(start,end,q) in enumerate([(0,24,query[:,:192]),(32,48,query[:,192:])]):
        bits=np.unpackbits(buf[:,start:end],axis=1)*2.-1
        x[:,:,j]=q@bits.T/np.sqrt(bits.shape[1])
    x[:,:,14]=n/4
    best=np.full(n.shape,np.inf)
    chosen=np.empty((*n.shape,4,4))
    for alpha in [0,.25,-.25,.5,-.5,.75,-.75,1.,-1.]:
        distances=np.log1p(abs(y[:,None]-np.clip(g+alpha*step,1,255)[None]))
        avg=np.where(valid[...,None],distances,0).sum(2)/n[...,None]
        score=avg.sum(2)
        change=score<best
        best[change]=score[change]
        chosen[change]=distances[change]
        x[change,2:6]=avg[change]
    vals=np.sort(np.where(valid[...,None],chosen,np.inf),axis=2)
    for j,f in enumerate([.5,.75]):
        idx=np.rint((n-1)*f).astype(int)
        x[:,:,6+4*j:10+4*j]=np.take_along_axis(vals,idx[:,:,None,None],axis=2)[:,:,0]
    return head(x)


class Reference:
    def setup(self,train):
        pass

    def add(self,entry,d,make,secondary):
        entry[2]['lab']=d['lab'][1::2,:16].astype('u1')

    def __call__(self,fold,views,target,model,bank,make,primary,secondary):
        self.primary=primary
        self.zero=[v for (_,angle),v in zip(views,target) if angle==0]
        assert len(self.zero)==4


def run():
    prefix,control,prior='tail-cohort','cyclic','probe-gallery'
    gs.rows,gs.audit=[],[]
    logs,checks=[],[]
    ref=Reference()
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,hook=ref,target_hook=ref):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,_=regression(select(source),select(target),.1,True)
        def shift(x):
            return (x-mu)@maps['both']
        group=source+ref.zero
        blob=b''.join(y['blob'] for _,_,y in group)
        query=np.vstack([y['query'] for _,_,y in group])
        lab=np.vstack([y['lab'] for _,_,y in group])
        bias=np.concatenate([shift(x)[:,0] for _,x,y in group]).copy()
        count=len(blob)//64
        assert count in (444,447) and len(bias)==2*count
        print(fold,count,len(blob),query.nbytes+lab.nbytes+bias.nbytes,flush=True)
        def top(a,role,side,elapsed):
            assert a.shape[1]==count
            i=np.argsort(-a,axis=1,kind='stable')[:,:4]
            avg=np.take_along_axis(a,i,axis=1).mean(1)
            assert np.allclose(avg,np.sort(a,axis=1)[:,-4:].mean(1))
            checks.append(dict(fold=fold,role=role,side=side,n=len(a),seconds=elapsed,
                original=(i<252).sum(),bank=(i>=252).sum(),tail=avg.sum(),
                src_max=a[:,:252].max(1).sum(),bank_max=a[:,252:].max(1).sum()))
            return avg
        for role,data in [('cal',cal),('dev',panels.values())]:
            for _,x,y in data:
                orig=compare(ref.primary,y['query'],y['lab'],y['blob'])
                assert np.allclose(orig,y['raw'],rtol=0,atol=1e-9)
                t=perf_counter()
                a=compare(ref.primary,y['query'],y['lab'],blob)-shift(x)[:,0,None]
                y['qtail']=top(a,role,'query',perf_counter()-t)
                t=perf_counter()
                scores=compare(ref.primary,query,lab,y['blob'])-bias[:,None]
                r=scores.reshape(count,2,-1).max(1).T
                assert np.array_equal(r,np.maximum(scores[::2],scores[1::2]).T)
                y['rtail']=top(r,role,'record',perf_counter()-t)
        configs={control:(0,0)}
        for name,w in [('query',1),('record',0),('both',.5)]:
            for penalty in [.25,.5]:
                configs[f'{name}_{penalty}']=w*penalty,(1-w)*penalty
        before={}
        for arm,(qw,rw) in configs.items():
            def adjust(v):
                (s,m,c,right,probe),x,y=v
                idx=2*probe+np.arange(len(x))%2
                win=(np.arange(len(s))[:,None]+s.argmax(2))%len(s)
                assert np.array_equal(y['raw'][idx,win],s.max(2))
                offset=shift(x)
                raw=s-offset[idx,0,None]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                extra=qw*y['qtail'][idx]+rw*y['rtail'][win]
                return raw,m,c-offset[idx,1]-extra,right,probe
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
    save(ROOT/f'{prefix}-cost.csv',checks)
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
