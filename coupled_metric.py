"""From CameraLab after gate_sweep."""
import gate_sweep as gs
from query_margin import (prepare,combine,normalize,np,ROOT,table,save,threadpool_limits,
                          head,FIELDS,project,batch,residuals)
from kiss_metric import moments


def views(model,d):
    return [normalize((d[k]-model[k+'_mean']).astype(float)) for k,_,_ in FIELDS]


def joined(model,d,enrollment):
    v=views(model,d)
    if enrollment:
        for a in v:
            pooled=normalize(a[::2].reshape(-1,2,768).mean(1))
            a[::2]=np.repeat(pooled,2,axis=0)
    z=np.hstack(v).astype('f')
    return dict(low=z,sig=z,lab=d['lab'])


def moment(model,d):
    v=views(model,d)
    n=len(v[0])//4
    a=np.hstack([normalize(x[::2].reshape(n,2,768).mean(1)) for x in v])
    q=np.hstack([x[1::2] for x in v])
    delta=q-np.repeat(a,2,axis=0)
    pos=delta.T@delta
    cross=np.outer(q.sum(0),a.sum(0))
    total=n*(q.T@q)+2*n*(a.T@a)-cross-cross.T
    c=np.stack([pos,(total-pos)/(n-1)])/(2*n)
    for i,x in enumerate(v):
        sl=slice(i*768,(i+1)*768)
        assert np.allclose(c[:,sl,sl],moments(x),atol=1.e-11)
    return c


def pool(model,panels):
    result=np.zeros((2,1536,1536))
    size=0
    for d in panels:
        n=len(d['low'])
        result+=moment(model,d)*n
        size+=n
    return result/size


def learn(c,strength,base,fold,stats):
    ab=c.copy()
    ab[:,:768,768:]*=strength
    ab[:,768:,:768]*=strength
    assert np.allclose(ab,ab.transpose(0,2,1))
    for i in (0,768):
        block=ab[:,i:i+768,i:i+768]
        ridge=np.trace(block.sum(0))/1536
        block+=ridge*np.eye(768)
    m=np.linalg.inv(ab[0])-np.linalg.inv(ab[1])
    val,u=np.linalg.eigh((m+m.T)/2)
    val=val.clip(min=0)
    root=(u*np.sqrt(val))@u.T
    assert np.allclose(root,root.T)
    stats.append(dict(fold=fold,strength=strength,effective=val.sum()**2/(val@val),
                      cross=2*(root[:768,768:]**2).sum()/val.sum()))
    out={}
    for i,(k,_,_) in enumerate(FIELDS):
        sl=slice(768*i,768*(i+1))
        width=base[k+'_proj'].shape[1]
        p=np.random.default_rng(2026).normal(size=(768,width)).astype('f')
        cols=root[:,sl]
        projected=(cols/np.sqrt((cols**2).sum()/768))@p
        if strength==0:
            assert np.allclose(projected[sl],base[k+'_proj'],atol=1e-6)
            assert np.max(abs(projected[768:] if i==0 else projected[:768]))<1.e-7
        out[k+'_mean']=np.zeros(1536,'f')
        out[k+'_proj']=projected.astype('f')
    return dict(base,**out) if strength else base


def run():
    refs=[]
    model,transforms,train,cal,halves=prepare(reference_output=refs)
    src=pool(model,[{k:v[i:i+160] for k,v in train.items()} for i in range(0,960,160)]+refs)
    gs.rows,gs.audit=[],[]
    stats,details=[],[]
    for fold in range(2):
        for k,_,_ in FIELDS:
            model[k+'_proj']=transforms[fold,'blend',k]
        c=(src+pool(model,halves[1-fold].values()))/2
        reference={}
        for arm,strength in [('full',0),('half',.5),('joint',1)]:
            active=learn(c,strength,model,fold,stats)
            def transform(d,role=True):
                return joined(model,d,role) if strength else d
            inputs=[transform(d,False) for (_,angle),d in halves[1-fold].items() if angle==0]
            bank={}
            for k,_,width in FIELDS:
                raw=np.vstack([d[k] for d in inputs])
                bank[k]=normalize(project(active,k,raw)[:,:width]).astype(float)
            res=residuals(bank)
            def process(d,info=None):
                export=[]
                pair=batch(active,bank,res,transform(d),[],export)['centroid']
                if info:
                    (blob,_),=export
                    rec=np.frombuffer(blob,'u1').reshape(-1,64)
                    if not strength:
                        reference[info]=rec
                    old=reference[info]
                    assert np.array_equal(old[:,24:32],rec[:,24:32]) and np.array_equal(old[:,48:],rec[:,48:])
                    diff=np.unpackbits(rec^old,axis=1).sum()
                    mate=np.arange(2*len(rec))[:,None]//2==np.arange(len(rec))
                    z=pair[0][:,:,:2]
                    details.append(dict(fold=fold,arm=arm,category=info[0],start=info[1],n=len(rec),
                        flips=diff,nonmate_corr=np.corrcoef(z[~mate].T)[0,1],mate_corr=np.corrcoef(z[mate].T)[0,1]))
                return pair
            a,b=process(train)
            primary,secondary=head(a),head(b)
            def score(d,info=None):
                x,y=process(d,info)
                return combine(primary(x),secondary(y))[0]['scaled_score']
            gs.observe(fold,arm,list(map(score,cal)),{k:score(d,k) for k,d in halves[fold].items()})
    old=[r for r in table('gate-sweep') if r['arm']=='centroid']
    new=[r for r in gs.rows if r['arm']=='full']
    assert len(old)==len(new)==64
    for a,b in zip(old,new):
        assert all(str(v)==a[k] for k,v in b.items() if k!='arm')
    assert len(gs.rows)==192 and len(gs.audit)==12
    for suffix,rows in [('',gs.rows),('-audit',gs.audit),('-fit',stats),('-codes',details)]:
        save(ROOT/('coupled-metric'+suffix+'.csv'),rows)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
