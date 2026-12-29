"""Train on fit only. Select gates on calibration only."""
from rug_features import records
from rug_report import report,gate,np,ROOT,save,threadpool_limits
from gallery_center import scores
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from hashlib import sha256


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def load(role,index):
    with np.load(ROOT/('rug-plane-'+role+'.npz')) as z:
        assert np.array_equal(z['sha'],[r['sha256'] for r in records(role)])
        return {k:z[k][:,index].astype(float) for k in ['low','sig','grid']}


def rotate(x):
    return np.stack([np.rot90(x,k,axes=(-3,-2)) for k in range(4)],axis=-4)


def align(a,b):
    faces=rotate(a)
    loss=abs(faces-b[...,None,:,:,:]).mean((-1,-2,-3))
    order=loss.argmin(-1)
    y=np.take_along_axis(faces,order[...,None,None,None,None],axis=-4).squeeze(-4)
    return y,np.diff(np.sort(loss,axis=-1)[...,:2],axis=-1)[...,0]


def grid_code(a,b):
    swap=np.array([x.tobytes()>y.tobytes() for x,y in zip(a,b)])[:,None,None,None]
    x,y=np.where(swap,b,a),np.where(swap,a,b)
    mid=(x+align(y,x)[0])/2
    l=np.rint(mid[...,0]).reshape(-1,16).astype('u1')
    c=np.clip(np.rint((mid[...,1:]-128)/5)+8,0,15).astype('u1')
    return np.c_[l,(16*c[...,0]+c[...,1]).reshape(-1,16)]


def pairs(data,model,start,mining_enabled=False):
    ix=np.arange(len(data['low'])).reshape(-1,8)[:,(start+2*np.arange(4))%8]
    n=len(ix)
    parts,query=[],[]
    mining=np.zeros((2*n,n))
    for k in ['low','sig']:
        x=data[k][ix]
        if mining_enabled:
            mining+=x[:,1::2].reshape(2*n,-1)@unit(x[:,::2].mean(1)).T
        z=unit(x-model[k+'_mean'])@model[k+'_proj']
        parts.append(np.packbits(z[:,0]+z[:,2]>=0,axis=1))
        query.append(unit(z[:,1::2].reshape(2*n,-1)))
    a,b=data['grid'][ix[:,0]],data['grid'][ix[:,2]]
    grid=grid_code(a,b)
    assert np.array_equal(grid,grid_code(b,a))
    blob=np.column_stack(parts+[grid]).tobytes()
    assert len(blob)==64*n
    rec=np.frombuffer(blob,'u1').reshape(n,64)
    sim=[q@(2.*np.unpackbits(rec[:,16*i:16*i+16],axis=1)-1).T/np.sqrt(128)
         for i,q in enumerate(query)]
    c=rec[:,48:].astype(float)
    g=np.stack([rec[:,32:48],128+5*(c//16-8),128+5*(c%16-8)],-1).reshape(n,4,4,3)
    q=data['grid'][ix[:,1::2].ravel()]
    v,gap=align(q[:,None],g[None])
    delta=np.log1p(abs(v-g[None]))
    lum=delta[...,0]
    def centered(x):
        u=x[...,0].reshape(*x.shape[:-3],16)
        return unit(u-u.mean(-1,keepdims=True))
    inner=lum[:,:,1:3,1:3].mean((2,3))
    outer=(lum.sum((2,3))-4*inner)/12
    fields=np.stack(sim+list(np.moveaxis(delta.mean((2,3)),2,0))+
                    [inner,outer,(centered(v)*centered(g)[None]).sum(-1),gap],-1)
    assert fields.shape==(2*n,n,9) and np.isfinite(fields).all()
    return fields,mining


def train(data):
    model={}
    for k in ['low','sig']:
        model[k+'_mean']=data[k].mean(0)
        model[k+'_proj']=np.random.default_rng(2026).normal(size=(data[k].shape[1],128))
    xs,ys,ws=[],[],[]
    for j in range(4):
        vals,mine=pairs(data,model,j,True)
        n=mine.shape[1]
        y=np.arange(2*n)[:,None]//2==np.arange(n)
        nearest=np.argsort(np.where(y,np.inf,-mine),axis=1,kind='stable')[:,:4]
        w=.5*y+.25*(~y)/(n-1)
        assert not np.take_along_axis(y,nearest,axis=1).any()
        w[np.arange(2*n)[:,None],nearest]+=.25/4
        assert np.allclose(w.sum(1),1)
        xs.append(vals.reshape(-1,9))
        ys.append(y.ravel())
        ws.append(w.ravel())
    x,y,w=np.vstack(xs),np.concatenate(ys),np.concatenate(ws)
    sc=StandardScaler().fit(x,sample_weight=w)
    clf=LogisticRegression(C=1,max_iter=500,tol=1e-9).fit(sc.transform(x),y,sample_weight=w)
    assert clf.n_iter_[0]<500
    model['w']=clf.coef_[0]/sc.scale_
    model['b']=clf.intercept_[0]-sc.mean_@model['w']
    assert np.allclose(x@model['w']+model['b'],clf.decision_function(sc.transform(x)))
    return model


def evaluate(data,model):
    return [scores(pairs(data,model,j)[0]@model['w']+model['b'],0) for j in range(4)]


if __name__=='__main__':
    with threadpool_limits(1):
        rows=[]
        for i,name in enumerate(['box','quad']):
            fit=load('fit',i)
            model=train(fit)
            cal=evaluate(load('cal',i),model)
            gates=gate(cal)
            rows.extend(report(name,'fit',evaluate(fit,model),gates))
            rows.extend(report(name,'cal',cal,gates))
            path=ROOT/('rug-'+name+'-frozen.npz')
            np.savez(path,**model,gates=gates)
            print(name,sha256(path.read_bytes()).hexdigest(),gates)
        save(ROOT/'rug-planar.csv',rows)
