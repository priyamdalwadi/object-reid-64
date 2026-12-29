"""Run from CameraLab after half_complete_extract and probe_gallery."""
from probe_gallery import samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits
from band_grad import manifest
from record64 import normalize


class Completion:
    def __init__(self):
        self.records=manifest()+[r for r in table('final-eligible') if r['role']=='ref']
        with np.load(ROOT/'half-complete.npz') as cache:
            assert np.array_equal(cache['sha'],[r['sha256'] for r in self.records])
            self.v=cache['v']
        assert self.v.shape==(6216,1536) and np.allclose(np.linalg.norm(self.v.reshape(-1,768),axis=1),1)

    def apply(self,d,i,sl):
        out=dict(d)
        for k,v in zip(['low','sig'],np.split(self.v[i],2,axis=1)):
            old=d[k][sl]
            assert np.allclose(np.linalg.norm(old,axis=1),1,atol=1e-5)
            new=v if self.mode=='complete' else normalize(v+old)
            assert np.allclose(np.linalg.norm(new,axis=1),1,atol=1e-5)
            out[k]=d[k].copy()
            out[k][sl]=new
        return out

    def inputs(self,d,i):
        if self.mode in ('cyclic','query'):
            return d
        return self.apply(d,i,slice(None))

    def reference(self,d,cat):
        i=np.array([j for j in range(6024,6216) if self.records[j]['category']==cat])
        assert len(i)==48
        return self.inputs(d,i)

    def comparison(self,clean,d):
        if self.mode!='query':
            return clean
        return self.apply(clean,d['lab'][1::2,-1].astype(int),slice(1,None,2))


def run():
    prefix,control,prior='half-complete','cyclic','probe-gallery'
    gs.rows,gs.audit=[],[]
    logs=[]
    adapter=Completion()
    configs=[control,'query','complete','fusion']
    before={}
    for arm in configs:
        adapter.mode=arm
        print(arm,flush=True)
        for fold,source,target,cal,panels in samples([.5],enrich,np.arange(6024)[:,None],
                                                   records=True,adapter=adapter):
            def change(v):
                base,x,y=v
                return base,x[:,:-1],y['cyclic']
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
                ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                hit=ok[:,:44]&right
                err=ok[:,44:]
                buf=np.frombuffer(panels[k][2]['blob'],'u1').reshape(len(s),64)
                if arm==control:
                    before[fold,k]=hit,err,buf
                oldhit,olderr,old=before[fold,k]
                assert np.array_equal(old[:,24:32],buf[:,24:32])
                assert np.array_equal(old[:,48:],buf[:,48:])
                if arm=='query':
                    assert np.array_equal(old,buf)
                for h in [0,1]:
                    a,b=thin[:,:44]==h,thin[:,44:]==h
                    logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h,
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
