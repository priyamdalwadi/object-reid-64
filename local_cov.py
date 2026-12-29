"""Development run from CameraLab after probe_gallery."""
from probe_gallery import samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits
from probe_offset import head,combine,normalize,FIELDS,project
from band_grad import manifest
from scipy.special import softmax
from time import perf_counter


class Local:
    fields={'both4':(4,4),'both16':(16,16),'enroll4':(4,0),'query4':(0,4)}

    def __init__(self):
        self.ids=np.unique([r['spin'] for r in manifest()],return_inverse=True)[1]
        self.audit=[]

    def identity(self,d):
        return self.ids[d['lab'][:,-1].astype(int)]

    def bind(self,fold,model,bank,views):
        self.fold,self.model,self.bank=fold,model,bank
        self.owner=np.concatenate([self.identity(d) for (_,a),d in views.items() if a==0])
        assert len(self.owner)==len(bank['low'])==4*len(set(self.owner))
        self.checked=set()

    def update(self,k,role,ids,base,score):
        ref=self.bank[k]
        start=perf_counter()
        ix=np.argsort(-score,axis=1,kind='stable')[:,:32]
        w=softmax(np.take_along_axis(score,ix,axis=1),axis=1)
        rows=ref[ix]
        mean=(rows*w[:,:,None]).sum(1,keepdims=True)
        v=(rows-mean)*np.sqrt(w[:,:,None])
        a=v@v.transpose(0,2,1)
        b=v@base[:,:,None]
        common=perf_counter()-start
        output={0:base}
        for lam in [4,16]:
            t=perf_counter()
            coeff=np.linalg.solve(np.eye(32)+lam*a,b)
            u=base-lam*(v.transpose(0,2,1)@coeff)[:,:,0]
            assert np.linalg.norm(u,axis=1).min()>1e-6
            out=output[lam]=normalize(u)
            elapsed=perf_counter()-t
            if (k,role,lam) not in self.checked:
                direct=np.linalg.solve(np.eye(base.shape[1])+lam*v[0].T@v[0],base[0])
                assert np.allclose(direct,u[0],atol=1e-10)
                self.checked.add((k,role,lam))
            members=self.owner[ix]
            own=np.isin(ids,self.owner)
            assert own.all() or not own.any()
            self.audit.append(dict(fold=self.fold,branch=k,role=role,lam=lam,bank=int(own.all()),
                n=len(ix),seconds=common+elapsed,eff=(1/(w*w).sum(1)).sum(),
                distinct=sum(len(set(m)) for m in members),self_hits=(members==ids[:,None]).any(1).sum(),
                flips=((base>=0)!=(out>=0)).sum(),bits=base.size,
                degrees=np.degrees(np.arccos(np.clip((base*out).sum(1),-1,1))).sum()))
        return output

    def features(self,d,a,b,export,directions):
        buf=np.frombuffer(export[0][0],'u1').reshape(-1,64)
        ids=self.identity(d)
        assert (ids.reshape(-1,4)==ids[::4,None]).all()
        en,qu={},{}
        for i,(k,start,width) in enumerate(FIELDS):
            mu=self.model[k+'_mean']
            x=normalize(d[k][::2]-mu).reshape(-1,2,len(mu)).mean(1)+mu
            z=normalize(project(self.model,k,x)[:,:width]).astype(float)
            q=normalize(normalize(d[k][1::2]-mu)@self.model[k+'_proj'][:,:width]).astype(float)
            ref=self.bank[k]
            r=(np.where(z>=0,1.,-1.)@ref.T)/(np.sqrt(width)*.05)
            s=(q@ref.T)/.05
            for v,score,stored in [(z,r,directions[i]),(q,s,directions[i+4])]:
                assert stored[0]==k
                assert np.allclose(normalize(v-.5*(softmax(score,axis=1)@ref)),stored[1],atol=1e-10)
            assert np.array_equal(directions[i][1],directions[i+2][1])
            en[k]=self.update(k,'enroll',ids[::4],directions[i][1],r)
            qu[k]=self.update(k,'query',ids[1::2],directions[i+4][1],s)
        for name,(left,right) in [('zero',(0,0)),*self.fields.items()]:
            rec=buf.copy()
            for k,start,width in FIELDS:
                rec[:,start:start+width//8]=np.packbits(en[k][left]>=0,axis=1)
            blob=rec.tobytes()
            assert len(blob)==64*len(rec)
            rec=np.frombuffer(blob,'u1').reshape(-1,64)
            assert np.array_equal(rec[:,24:32],buf[:,24:32]) and np.array_equal(rec[:,48:],buf[:,48:])
            if left==0:
                assert blob==export[0][0]
            x,y=a.copy(),b.copy()
            for j,(k,start,width) in enumerate(FIELDS):
                bits=np.unpackbits(rec[:,start:start+width//8],axis=1)*2.-1.
                x[:,:,j]=y[:,:,j]=qu[k][right]@bits.T/np.sqrt(width)
            if name=='zero':
                assert np.array_equal(x,a) and np.array_equal(y,b)
            else:
                yield name,x,y

    def fit(self,*args):
        self.models={name:(head(a),head(b)) for name,a,b in self.features(*args)}

    def add(self,entry,d,*args):
        for name,a,b in self.features(d,*args):
            f,h=self.models[name]
            entry[2][name]=f(a),h(b)


def run():
    prefix,control,prior='local-cov','cyclic','probe-gallery'
    gs.rows,gs.audit=[],[]
    logs=[]
    local=Local()
    configs=[control,*local.fields]
    for fold,source,target,cal,panels in samples([.5],enrich,np.arange(6024)[:,None],
                                              records=True,pair_hook=local):
        before={}
        for arm in configs:
            def change(v):
                base,x,y=v
                if arm==control:
                    return base,x[:,:-1],y['cyclic']
                z,u=y[arm]
                entry=enrich((combine(z,u)[0]['scaled_score'],x[:,:-1],{}),z,u)
                return entry[0],entry[1],entry[2]['cyclic']
            maps,mu,_=regression(list(map(change,source)),list(map(change,target)),.1,True)
            def adjust(v):
                (s,m,c,right,probe),x,_=change(v)
                idx=2*probe+np.arange(len(x))%2
                shift=(x-mu)@maps['both']
                raw=s-shift[idx,0,None]
                assert np.array_equal(raw.argmax(2),s.argmax(2))
                return raw,m,c-shift[idx,1],right,probe
            tests={k:adjust(v) for k,v in panels.items()}
            gs.observe(fold,arm,list(map(adjust,cal)),tests)
            gate=gs.audit[-2]
            for k,(s,m,c,right,probe) in tests.items():
                idx=2*probe+np.arange(probe.shape[1])%2
                thin=panels[k][1][idx,0]<np.log(.5)
                strata=thin.astype(int)
                ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                hit=ok[:,:44]&right
                err=ok[:,44:]
                if arm==control:
                    before[k]=hit,err
                oldhit,olderr=before[k]
                for h in np.unique(strata):
                    a,b=strata[:,:44]==h,strata[:,44:]==h
                    logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h,
                        known=a.sum(),absent=b.sum(),rank=(right&a).sum(),
                        correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                        unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
    save(ROOT/f'{prefix}-cost.csv',local.audit)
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
