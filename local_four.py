"""From CameraLab after local_four_extract and probe_gallery."""
from probe_gallery import samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits
from probe_offset import head,combine,normalize
from band_grad import manifest


class Local:
    fields={'pad':None,'texture':[0,1,2,3],'width':[4,5,6,7],'mixed':[0,1,4,7]}

    def __init__(self):
        with np.load(ROOT/'local-four.npz') as cache:
            assert np.array_equal(cache['sha'],[r['sha256'] for r in manifest()])
            self.codes,self.rough=cache['codes'],cache['rough']
        assert self.codes.shape==(6024,8)

    def features(self,d,a,b,export,directions):
        buf=np.frombuffer(export[0][0],'u1').reshape(-1,64)
        q=directions[-2][1]
        signs=np.unpackbits(buf[:,:24],axis=1)*2.-1
        assert np.allclose(q@signs.T/np.sqrt(192),a[:,:,0])
        q=normalize(q[:,:160])
        code=self.codes[d['lab'][:,-1].astype(int)]
        def pool(x,y):
            n=(x>0).astype(int)+(y>0)
            return np.rint((x.astype(float)+y)/np.maximum(n,1)).astype('u1')
        g=pool(code[::4],code[2::4])
        assert np.array_equal(g,pool(code[2::4],code[::4]))
        for name,col in self.fields.items():
            tmp=buf.copy()
            tmp[:,20:24]=0 if col is None else g[:,col]
            blob=tmp.tobytes()
            assert len(blob)==64*len(g)
            stored=np.frombuffer(blob,'u1').reshape(-1,64)
            assert np.array_equal(stored[:,:20],buf[:,:20]) and np.array_equal(stored[:,24:],buf[:,24:])
            sim=q@(np.unpackbits(stored[:,:20],axis=1)*2.-1).T/np.sqrt(160)
            x,y=a.copy(),b.copy()
            x[:,:,0]=y[:,:,0]=sim
            if col is not None:
                query=code[1::2,col].astype(float)[:,None,:]
                ref=stored[None,:,20:24]
                dist=np.log1p(np.where((query>0)&(ref>0),abs(query-ref),16))
                x,y=np.dstack([x,dist]),np.dstack([y,dist])
            yield name,x,y

    def fit(self,*args):
        self.models={name:(head(a),head(b)) for name,a,b in self.features(*args)}

    def add(self,entry,d,*args):
        for name,a,b in self.features(d,*args):
            f,h=self.models[name]
            entry[2][name]=f(a),h(b)


def run():
    prefix,control,prior='local-four','cyclic','probe-gallery'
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
                rough=local.rough[panels[k][1][idx,-1].astype(int)]
                strata=3*thin+np.where(rough<0,2,rough>=.1)
                ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                hit=ok[:,:44]&right
                err=ok[:,44:]
                if arm==control:
                    before[k]=hit,err
                oldhit,olderr=before[k]
                for h in np.unique(strata):
                    a,b=strata[:,:44]==h,strata[:,44:]==h
                    logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h//3,rough=h%3,
                        known=a.sum(),absent=b.sum(),rank=(right&a).sum(),
                        correct=(a&hit).sum(),gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                        unknown=(b&err).sum(),added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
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
