"""From CameraLab after cue_products."""
from pair_stack import (split,samples,enrich,regression,gs,np,ROOT,table,save,
                        threadpool_limits,Both,train,verify,transform,update,rerank)


from rival_angles import calibration


from cue_rivals import rivals
from spread_offset import separation,solve,interaction


class Short(Both):
    def repack(self,d,pair,export,directions):
        old,v=export[0]
        buf=np.frombuffer(old,'u1').reshape(-1,64).copy()
        wh=d['lab'][::2,16:18].astype(float)
        assert wh.min()>0 and len(wh)==2*len(buf)
        z=np.log2(wh[:,0]/wh[:,1]).reshape(-1,2).mean(1)
        buf[:,23]=np.rint((np.clip(z,-3,3)+3)*42.5).astype('u1')
        blob=buf.tobytes()
        export[0]=blob,v
        assert len(blob)==64*len(buf)
        rec=np.frombuffer(blob,'u1').reshape(-1,64)
        assert np.array_equal(rec[:,:23],np.frombuffer(old,'u1').reshape(-1,64)[:,:23])
        q=directions[-2][1][:,:184]
        norm=np.linalg.norm(q,axis=1,keepdims=True)
        assert norm.min()>0
        bits=np.unpackbits(rec[:,:23],axis=1).astype(float)*2-1
        sim=(q/norm)@bits.T/np.sqrt(184)
        assert np.allclose(np.linalg.norm(q/norm,axis=1),1)
        for a in pair:
            a[:,:,0]=sim
        self.clipped=int((abs(z)>3).sum())

    def add(self,entry,*args):
        super().add(entry,*args)
        entry[2]['clipped']=self.clipped


def features(v,short):
    out=rivals(v)
    if short:
        (s,_,_,_,probe),x,y=v
        buf=np.frombuffer(y['blob'],'u1').reshape(-1,64)
        idx=2*probe+np.arange(len(x))%2
        runner=(np.arange(len(s))[:,None]+np.argsort(-s,axis=2,kind='stable')[:,:,1])%len(s)
        assert (runner!=y['win']).all()
        def aspect(i):
            diff=buf[i,23]/42.5-3-x[idx,0]/np.log(2)
            return np.stack([diff,abs(diff),np.log1p(16*abs(diff)),np.exp(-16*abs(diff))],-1)
        z=aspect(y['win'])
        for key in ['margin','rank']:
            out[key+'_shape']=np.dstack([out[key],z,z-aspect(runner)])
    return out


def design(a,kind):
    base=interaction(a[...,:123],'gap')
    if kind=='base':
        return base
    z=a[...,123:]
    assert z.shape[-1] in (8,16)
    if kind=='interact':
        z=np.concatenate([z,z*np.tanh(a[...,1:2])],-1)
    return np.concatenate([base,z],-1)


def fit_extra(key,aug,t,w,offset,sd,configs,checks,fold):
    for kind in (['add','interact'] if key.endswith('_shape') else ['base']):
        p,g,n=solve(design(aug,kind),t,w,offset)
        p[:34]/=sd
        configs[key,kind]=p[:-1]


def evaluate(short,logs,prior,observer=None):
    expand=calibration()
    checks=[]
    fam=split()[1][:,80:].ravel()
    original=np.unique(fam,return_inverse=True)[1].repeat(2)
    def collect(fold,views,target,*args):
        labels.clear()
        for (cat,angle),(_,x,_) in zip(views,target):
            labels.extend([f'{cat}/{i//2}' for i in range(len(x))])
    labels=[]
    for fold,source,target,cal,panels in samples([.5],enrich,records=True,target_hook=collect,pair_hook=Short() if short else Both(),cal_views=expand):
        def select(group):
            return [(b,x,y['cyclic']) for b,x,y in group]
        maps,mu,center=regression(select(source),select(target),.1,True)
        ids=np.r_[original,251+np.unique(labels,return_inverse=True)[1]]
        primary=train(source,target,ids,center,mu,maps['both'],fold,[],products=True)
        spins=np.r_[np.arange(252).repeat(2),252+np.unique(labels,return_inverse=True)[1]]
        blocks=[features(v,short) for v in source+target]
        extra={key:np.vstack([b[key].reshape(-1,b[key].shape[-1]) for b in blocks]) for key in blocks[0] if key.startswith(('rank','margin'))}
        secondary,mn,sd=verify(source,target,ids,center,mu,maps['both'],fold,checks,spins,extra,fit_extra)
        gap,origin,_=regression(list(map(separation,source)),list(map(separation,target)),.1,True)
        assert np.array_equal(mu,origin)
        before={}
        for name in ['all96_scaled_secondary']:
            def prepare(v):
                return (*update(v,primary[name],mu,maps['both']),features(rerank(v,primary[name])[0],short))
            data={k:prepare(v) for k,v in panels.items()}
            training=list(map(prepare,cal))
            for mode in ('margin','rank'):
                for kind in (['base','add','interact'] if short else ['base']):
                    if observer and kind!='add':
                        continue
                    key=mode if kind=='base' else mode+'_shape'
                    _,mean,std=secondary[key]
                    slopes=secondary[key,kind]
                    def predict(v,entry):
                        (s,m,c,right,probe),xq,_,deltas=v
                        a=np.dstack([transform(xq,mn,sd,'spread'),(deltas[key]-mean)/std])
                        b=design(a,kind)
                        b[:,:,:34]=xq
                        x=entry[1]
                        shift=(x-origin)@gap['both']
                        idx=2*probe+np.arange(len(x))%2
                        return s,m,c+b@slopes-.5*shift[idx,1],right,probe
                    tests={k:predict(v,panels[k]) for k,v in data.items()}
                    cb=[predict(v,e) for v,e in zip(training,cal)]
                    arm=mode+'_'+(kind if short else 'conf0.5')
                    if observer:
                        observer(fold,arm,cb,tests)
                        continue
                    gs.observe(fold,arm,cb,tests,4,2000)
                    gate=gs.audit[-2]
                    for k,(s,m,c,right,probe) in tests.items():
                        ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                        hit=ok[:,:44]&right
                        err=ok[:,44:]
                        idx=2*probe+np.arange(probe.shape[1])%2
                        _,x,y=panels[k]
                        thin=x[idx,0]<np.log(.5)
                        rec=np.frombuffer(y['blob'],'u1').reshape(len(s),64)
                        i=fold,mode,k
                        if not short:
                            prior[i]=hit,err,rec
                        old,bad,full=prior[i]
                        assert np.array_equal(rec[:,:23],full[:,:23]) and np.array_equal(rec[:,24:],full[:,24:])
                        if kind=='base':
                            before[i]=hit,err,s
                        first,wrong,raw=before[i]
                        assert np.array_equal(raw,s)
                        for h in [0,1]:
                            a,b=thin[:,:44]==h,thin[:,44:]==h
                            logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h,
                                clipped=y.get('clipped',0) if not h else 0,
                                known=a.sum(),absent=b.sum(),correct=(hit&a).sum(),unknown=(err&b).sum(),
                                gained=(hit&~old&a).sum(),lost=(~hit&old&a).sum(),
                                added=(err&~bad&b).sum(),prevented=(~err&bad&b).sum(),
                                gain_short=(hit&~first&a).sum(),loss_short=(~hit&first&a).sum(),
                                add_short=(err&~wrong&b).sum(),prevent_short=(~err&wrong&b).sum()))


if __name__=='__main__':
    gs.rows,gs.audit=[],[]
    logs,prior=[],{}
    with threadpool_limits(1):
        evaluate(False,logs,prior)
        for arm in ['rank_conf0.5','margin_conf0.5']:
            old=[r for r in table('spread-offset') if r['arm']==arm]
            new=[r for r in gs.rows if r['arm']==arm]
            assert len(old)==len(new)==64
            assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
        evaluate(True,logs,prior)
    assert len(gs.rows)==512 and len(gs.audit)==32
    save(ROOT/'aspect-byte.csv',gs.rows)
    save(ROOT/'aspect-byte-audit.csv',gs.audit)
    save(ROOT/'aspect-byte-paired.csv',logs)
