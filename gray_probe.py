"""From CameraLab after gray_probe_extract and probe_gallery."""
from probe_gallery import samples,enrich,regression,gs,np,table,ROOT,save,threadpool_limits
from probe_interaction import training
from dual_gate import combine,normalize
from band_grad import manifest


class Gray:
    def __init__(self):
        cache=np.load(ROOT/'gray-probe.npz')
        self.v=cache['v']
        assert np.array_equal(cache['sha'],[r['sha256'] for r in manifest()])

    def gray(self,d):
        return self.v[d['lab'][1::2,-1].astype(int)]

    def setup(self,d):
        self.mean=self.gray(d).mean(0)

    def add(self,entry,d,make,secondary):
        y=entry[2]
        gray=self.gray(d)
        mixed=dict(d)
        changes=[]
        features=[]
        for k,g,mu in zip(['low','sig'],np.split(gray,2,axis=1),np.split(self.mean,2)):
            a=normalize(d[k][1::2])
            changes.append(1-(a*g).sum(1))
            features.append(normalize(g-mu)/np.sqrt(2))
            mixed[k]=d[k].copy()
            mixed[k][1::2]=normalize(a+g)
        export=[]
        _,v=make(mixed,export)
        assert y['blob']==export[0][0]
        y['mixed']=secondary(v)
        y['features']=np.column_stack([*features,*changes])
        y['lab']=d['lab'][1::2,:16].reshape(-1,4,4).astype(float)


def variant(v,mixed):
    _,x,y=v
    z,u=y['raw'],y['mixed' if mixed else 'secondary']
    block=combine(z,u)[0]['scaled_score']
    return enrich((block,x,dict(y)),z,u)


def colors(y,idx,win):
    g=np.frombuffer(y['blob'],'u1').reshape(-1,64)[:,48:].reshape(-1,4,4)
    q=y['lab'][idx]
    valid=g[win][...,0]>0
    good=q[...,0]>0
    def distance(delta,mask):
        assert mask.sum(2).min()>0
        return (np.linalg.norm(delta,axis=3)*mask).sum(2)/mask.sum(2)
    return distance(q[...,1:3]-128.5,good),distance(q[...,1:3]-g[win][...,1:3],valid&good)


def run():
    gs.rows,gs.audit=[],[]
    logs=[]
    index=np.arange(6024)[:,None]
    configs=dict(cyclic=(False,False),extra=(False,True),mix=(True,False),both=(True,True))
    for fold,src,tgt,cal,panels in samples([.5],extra_inputs=index,records=True,hook=Gray()):
        _,w,_,_=training(src,tgt)
        data=np.vstack([v[2]['features'][:,-2:] for v in src+tgt])
        avg=np.average(data,axis=0,weights=w)
        sd=np.sqrt(np.average((data-avg)**2,axis=0,weights=w))
        assert sd.min()>1.e-6
        prev={}
        for arm,(mix,extra) in configs.items():
            def inputs(x,y):
                if not extra:
                    return x[:,:-1].copy()
                f=y['features']
                return np.hstack([x[:,:-1],f[:,:-2],(f[:,-2:]-avg)/sd])
            def group(items):
                return [(b,inputs(x,y),y['cyclic']) for b,x,y in [variant(v,mix) for v in items]]
            maps,mu,_=regression(group(src),group(tgt),.1,True)
            if arm=='cyclic':
                raw_map,raw_mu=maps['both'][:,0],mu
            def adjust(v):
                (s,m,c,right,probe),x,y=variant(v,mix)
                idx=2*probe+np.arange(len(x))%2
                raw=s-((x[:,:-1]-raw_mu)@raw_map)[idx,None]
                conf=c-((inputs(x,y)-mu)@maps['both'][:,1])[idx]
                assert np.array_equal(s,v[0][0]) and np.array_equal(raw.argmax(2),s.argmax(2))
                return raw,m,conf,right,probe
            tests={k:adjust(v) for k,v in panels.items()}
            gs.observe(fold,arm,list(map(adjust,cal)),tests)
            gate=gs.audit[-2]
            for key,(s,m,c,right,probe) in tests.items():
                idx=2*probe+np.arange(probe.shape[1])%2
                win=(np.arange(len(s))[:,None]+s.argmax(2))%len(s)
                ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                hit=ok[:,:44]&right
                err=ok[:,44:]
                if arm=='cyclic':
                    prev[key]=hit,err,s,colors(panels[key][2],idx,win)
                oldhit,olderr,orig,colorset=prev[key]
                assert np.array_equal(orig,s)
                for cue,value in zip(['chroma','difference'],colorset):
                    for high in [0,1]:
                        valid=(value>=10)==high
                        a,b=valid[:,:44],valid[:,44:]
                        logs.append(dict(fold=fold,arm=arm,category=key[0],start=key[1],cue=cue,high=high,
                            gained=(a&hit&~oldhit).sum(),lost=(a&~hit&oldhit).sum(),
                            added=(b&err&~olderr).sum(),prevented=(b&~err&olderr).sum()))
    old=[r for r in table('probe-gallery') if r['arm']=='cyclic']
    new=[r for r in gs.rows if r['arm']=='cyclic']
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
    save(ROOT/'gray-probe.csv',gs.rows)
    save(ROOT/'gray-probe-audit.csv',gs.audit)
    save(ROOT/'gray-probe-paired.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
