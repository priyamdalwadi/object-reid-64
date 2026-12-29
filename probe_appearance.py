"""From CameraLab after probe_interaction and band_grad."""
from probe_interaction import evaluate,training,regression,np,ROOT,threadpool_limits


def extract():
    lab=np.load(ROOT/'side-delta.npy')[:,:16].reshape(-1,4,4)
    texture=np.load(ROOT/'band-grad.npy')
    assert np.array_equal(lab[:,:,3],texture[:,0])
    mask=lab[:,:,0]>0
    assert np.array_equal(mask,texture[:,3]>0)
    bands=np.dstack([lab[:,:,:3],np.log1p(lab[:,:,3].astype(float)),
                     np.log1p(texture[:,3].astype(float))])
    n=np.maximum(mask.sum(1),1)[:,None]
    mean=(bands*mask[:,:,None]).sum(1)/n
    sd=np.sqrt((((bands-mean[:,None])**2)*mask[:,:,None]).sum(1)/n)
    features=np.column_stack([mean,sd,mask.mean(1)])
    assert features.shape==(6024,11) and np.isfinite(features).all()
    return features


def fit(source,target):
    raw,w,mu,_=training(source,target)
    assert raw.shape[1]==1548
    sd=np.sqrt(np.average((raw[:,-11:]-mu[-11:])**2,axis=0,weights=w))
    sd[sd<1e-12]=1
    def appearance(x):
        return np.tanh((x[:,-11:]-mu[-11:])/sd)/np.sqrt(11)
    center=np.average(appearance(raw),axis=0,weights=w)
    i,j=np.triu_indices(11)
    def features(x,mode):
        a=appearance(x)-center
        base=x[:,:-11]
        if mode=='cyclic':
            return base
        if mode=='surface':
            return np.column_stack([x[:,0],a])
        if mode=='add':
            return np.hstack([base,a])
        quad=a[:,i]*a[:,j]*np.where(i==j,1,np.sqrt(2))
        assert np.allclose((quad**2).sum(1),(a**2).sum(1)**2)
        return np.hstack([base,a,quad])
    def solve(mode):
        def inputs(group):
            return [(b,features(x,mode),y['cyclic']) for b,x,y in group]
        maps,m,_=regression(inputs(source),inputs(target),.1,True)
        return lambda x:(features(x,mode)-m)@maps['both']
    return {mode:solve(mode) for mode in ['cyclic','surface','add','quadratic']}


if __name__=='__main__':
    with threadpool_limits(1):
        evaluate(fit,'probe-appearance',extra_inputs=extract())
