"""Run from CameraLab after face_palette_extract and probe_gallery."""
from probe_gallery import samples,enrich,regression,gs,np,ROOT,table,save,threadpool_limits
from probe_offset import head,combine,normalize
from band_grad import manifest


def quantize(c):
    return np.rint(c*[.63,.5,.5]+[0,16,16])


def words(c):
    a,b,d=np.moveaxis(np.clip(quantize(c),0,[63,31,31]).astype('uint16'),-1,0)
    return (a<<10)|(b<<5)|d


def pack(c):
    faces=np.sort(words(c),axis=-1).astype('uint32')
    codes=np.sort((faces[:,:,0]<<16)|faces[:,:,1],axis=1)
    return np.ascontiguousarray(codes,dtype='>u4').view('u1')


def decode(buf):
    v=np.ascontiguousarray(buf).view('>u2')
    c=(np.stack([v>>10,(v>>5)&31,v&31],axis=-1).astype(float)-[0,16,16])*[100/63,2,2]
    assert np.array_equal(words(c),v)
    return c


def compare(q,w,g):
    err=abs(q[:,None,:,None,:]-g[None,:,None,:,:])
    length=np.linalg.norm(err,axis=-1)
    def directed(e,d):
        pick=d.argmin(3)
        delta=np.take_along_axis(e,pick[...,None,None],axis=3)[:,:,:,0,:]
        return (np.log1p(delta)*w[:,None,:,None]).sum(2),(d.min(3)*w[:,None,:]).sum(2)
    forward,_=directed(err,length)
    reverse=np.take_along_axis(err,length.argmin(2)[:,:,None,:,None],axis=2)[:,:,0]
    reverse=np.log1p(reverse).mean(2)
    a,l=directed(err[:,:,:,:2],length[:,:,:,:2])
    b,r=directed(err[:,:,:,2:],length[:,:,:,2:])
    first=l[:,:,None]<=r[:,:,None]
    return dict(directed=forward,symmetric=np.dstack([forward,reverse]),
                separate=np.dstack([np.where(first,a,b),np.where(first,b,a)]))


class Local:
    fields=['pad','directed','symmetric','separate']

    def __init__(self):
        with np.load(ROOT/'face-palette.npz') as cache:
            assert np.array_equal(cache['sha'],[r['sha256'] for r in manifest()])
            self.c,self.w,self.mean=cache['centers'],cache['weights'],cache['mean']
        assert np.allclose((self.c*self.w[:,:,None]).sum(1),self.mean)
        v=quantize(self.c)
        print('clipped',((v<0)|(v>[63,31,31])).sum((0,1)),flush=True)

    distances=staticmethod(compare)

    def features(self,d,a,b,export,directions):
        buf=np.frombuffer(export[0][0],'u1').reshape(-1,64)
        q=directions[-2][1]
        signs=np.unpackbits(buf[:,:24],axis=1)*2.-1
        assert np.allclose(q@signs.T/np.sqrt(192),a[:,:,0])
        q=normalize(q[:,:128])
        rows=d['lab'][:,-1].astype(int)
        c=self.c[rows[::2]].reshape(-1,2,2,3)
        block=pack(c)
        assert np.array_equal(block,pack(c[:,::-1,::-1]))
        for name in self.fields:
            tmp=buf.copy()
            tmp[:,16:24]=0 if name=='pad' else block
            blob=tmp.tobytes()
            assert len(blob)==64*len(c)
            stored=np.frombuffer(blob,'u1').reshape(-1,64)
            assert np.array_equal(stored[:,:16],buf[:,:16]) and np.array_equal(stored[:,24:],buf[:,24:])
            sim=q@(np.unpackbits(stored[:,:16],axis=1)*2.-1).T/np.sqrt(128)
            x,y=a.copy(),b.copy()
            x[:,:,0]=y[:,:,0]=sim
            if name!='pad':
                v=rows[1::2]
                if name==self.fields[1]:
                    distances=self.distances(self.c[v],self.w[v],decode(stored[:,16:24]))
                dist=distances[name]
                x,y=np.dstack([x,dist]),np.dstack([y,dist])
            yield name,x,y

    def similar(self,v):
        (_,_,_,_,probe),x,y=v
        n=len(probe)
        idx=2*probe+np.arange(2*n)%2
        gallery=(np.arange(n)[:,None]+np.arange(22))%n
        color=y['avg'][::2].reshape(n,2,3).mean(1)
        dist=np.linalg.norm(y['avg'][1::2][idx,None]-color[gallery][:,None],axis=-1)
        return np.where(gallery[:,None]==probe[:,:,None],np.inf,dist).min(2)<=5

    def fit(self,*args):
        self.models={name:(head(a),head(b)) for name,a,b in self.features(*args)}

    def add(self,entry,d,*args):
        entry[2]['avg']=self.mean[d['lab'][:,-1].astype(int)]
        for name,a,b in self.features(d,*args):
            f,h=self.models[name]
            entry[2][name]=f(a),h(b)


def run(prefix='face-palette',factory=Local):
    control,prior='cyclic','probe-gallery'
    gs.rows,gs.audit=[],[]
    logs=[]
    local=factory()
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
                similar=local.similar(panels[k])
                rivals,near=similar[:,:44],similar[:,44:]
                ok=(s.max(2)>=gate['t'])&(c>=gate['h'])
                hit=ok[:,:44]&right
                err=ok[:,44:]
                if arm==control:
                    before[k]=hit,err
                oldhit,olderr=before[k]
                for h in np.unique(strata):
                    a,b=strata[:,:44]==h,strata[:,44:]==h
                    logs.append(dict(fold=fold,arm=arm,category=k[0],start=k[1],thin=h,near=(b&near).sum(),
                        near_known=(a&rivals).sum(),near_hit=(a&rivals&hit).sum(),
                        near_gain=(a&rivals&hit&~oldhit).sum(),near_loss=(a&rivals&~hit&oldhit).sum(),
                        near_err=(b&near&err).sum(),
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
    if prefix!='face-palette':
        for arm in ['pad','directed']:
            old=[r for r in table('face-palette') if r['arm']==arm]
            new=[r for r in gs.rows if r['arm']==arm]
            assert len(old)==len(new)==64
            assert all(str(v)==a[k] for a,b in zip(old,new) for k,v in b.items())
    save(ROOT/f'{prefix}.csv',gs.rows)
    save(ROOT/f'{prefix}-audit.csv',gs.audit)
    save(ROOT/f'{prefix}-paired.csv',logs)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
