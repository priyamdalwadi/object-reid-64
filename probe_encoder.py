"""From CameraLab after unicom_extract and probe_gallery."""
from probe_gallery import samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits
from band_grad import manifest
from record64 import normalize


class Encoder:
    def __init__(self):
        self.records=manifest()+[r for r in table('final-eligible') if r['role']=='ref']
        with np.load(ROOT/'unicom.npz') as cache:
            assert np.array_equal(cache['sha'],[r['sha256'] for r in self.records])
            self.v=cache['vectors']
        assert self.v.shape==(6216,512) and np.allclose(np.linalg.norm(self.v,axis=1),1)

    def inputs(self,d,i):
        if self.mode=='original':
            return d
        v=self.v[i]
        if self.mode=='fusion':
            assert np.allclose(np.linalg.norm(d['low'],axis=1),1)
            v=np.hstack([d['low'],v])/np.float32(np.sqrt(2))
        return dict(d,low=v)

    def reference(self,d,cat):
        i=np.array([j for j in range(6024,6216) if self.records[j]['category']==cat])
        assert len(i)==48
        return self.inputs(d,i)

    def setup(self,d):
        self.mu=self.v[d['lab'][:,-1].astype(int)].mean(0)

    def add(self,entry,d,make,secondary):
        v=self.v[d['lab'][1::2,-1].astype(int)]
        entry[2]['uni']=normalize((v-self.mu).astype(float))


def run():
    prefix,control,prior='probe-encoder','cyclic','probe-gallery'
    gs.rows,gs.audit=[],[]
    logs=[]
    encoder=Encoder()
    configs=['cyclic','add','replace','all','fusion']
    before={}
    for mode,arms in [('original',configs[:3]),('all',['all']),('fusion',['fusion'])]:
        encoder.mode=mode
        for fold,source,target,cal,panels in samples([.5],enrich,np.arange(6024)[:,None],
                                                  records=True,hook=encoder,adapter=encoder):
            for arm in arms:
                def inputs(x,y):
                    v=x[:,1:-1]
                    if arm=='add':
                        v=np.hstack([v*np.sqrt(2),y['uni']])/np.sqrt(3)
                    if arm=='replace':
                        v=np.hstack([y['uni']/np.sqrt(2),v[:,-768:]])
                    assert np.allclose(np.linalg.norm(v,axis=1),1)
                    return np.column_stack([x[:,0],v])
                def select(group):
                    return [(b,inputs(x,y),y['cyclic']) for b,x,y in group]
                maps,mu,_=regression(select(source),select(target),.1,True)
                def adjust(v):
                    (s,m,c,right,probe),x,y=v
                    idx=2*probe+np.arange(len(x))%2
                    shift=(inputs(x,y)-mu)@maps['both']
                    raw=s-shift[idx,0,None]
                    assert np.array_equal(raw.argmax(2),s.argmax(2))
                    return raw,m,c-shift[idx,1],right,probe
                tests={k:adjust(v) for k,v in panels.items()}
                gs.observe(fold,arm,list(map(adjust,cal)),tests)
                gate=gs.audit[-2]
                for k,(s,m,c,right,probe) in tests.items():
                    idx=2*probe+np.arange(probe.shape[1])%2
                    thin=panels[k][1][idx,0]<np.log(.5)
                    ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                    hit=ok[:,:44]&right
                    err=ok[:,44:]
                    buf=np.frombuffer(panels[k][2]['blob'],'u1').reshape(-1,64)
                    if arm==control:
                        before[fold,k]=hit,err,buf,s.argmax(2)
                    oldhit,olderr,old,rank=before[fold,k]
                    assert np.array_equal(old[:,24:],buf[:,24:])
                    if mode=='original':
                        assert np.array_equal(old,buf) and np.array_equal(rank,s.argmax(2))
                    for h in [0,1]:
                        a,b=thin[:,:44]==h,thin[:,44:]==h
                        logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h,
                            changed=((rank!=s.argmax(2))&(thin==h)).sum(),rank=(a&right).sum(),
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
